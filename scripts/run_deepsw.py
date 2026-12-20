"""Runner DeepSWE (Harbor format) para o agentic-bench.

Por task:
  1. pull da imagem ECR ([environment] docker_image)
  2. container do agente (--network none, como manda o task.toml) + loop ReAct
     com tool-calling e compactação pi-style (agenticbench.react)
  3. collect: git add/commit + `git diff --binary <base> HEAD` => model.patch
  4. verificador separado: build da imagem tests/Dockerfile (testes ocultos embutidos)
     + `bash /tests/test.sh` => /logs/verifier/reward.json (reward binário 0/1).
     Antes do build, os COPY sources de tests/Dockerfile são validados contra os
     arquivos que o runner copia para o build context (issue #5 — falha cedo).
  5. cleanup das imagens (disco do guest é escasso)

Modo --oracle: aplica solution/solution.patch em vez de rodar o modelo (valida o
pipeline de grading sem inference).

Uso (container agentic-bench com socket docker montado):
  python3 scripts/run_deepsw.py --model chrizzn --base-url http://192.168.0.100:5000/v1
  python3 scripts/run_deepsw.py --oracle --limit 1
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from agenticbench.compact import CompactionPolicy  # noqa: E402
from agenticbench.ctx import ctx_limit as _ctx_limit  # noqa: E402
from agenticbench.react import chat_tools_fn, react_loop, SYSTEM_DEFAULT  # noqa: E402

DEEPSWE_ROOT = Path(__file__).resolve().parents[1] / ".cache/deep-swe"

# Arquivos que o runner copia para o build context do verifier (ver run_task).
# Qualquer COPY/ADD de tests/Dockerfile fora deste conjunto quebra o build do
# docker — validado antecipadamente em _validate_verifier_dockerfile (issue #5).
VERIFIER_CONTEXT_FILES = ("test.sh", "test.patch", "grader.py", "config.json")


def _validate_verifier_dockerfile(task_dir: Path) -> None:
    """Falha cedo se tests/Dockerfile pedir COPY/ADD de arquivo fora do build context.

    O runner só copia VERIFIER_CONTEXT_FILES (+ artifacts/model.patch, adicionado
    pelo próprio runner após esta validação) para o contexto. Um COPY com outra
    origem só falha no `docker build` — aqui vira SystemExit com mensagem clara.
    """
    dockerfile = task_dir / "tests" / "Dockerfile"
    try:
        text = dockerfile.read_text()
    except OSError as e:
        raise SystemExit(f"{task_dir.name}: falha ao ler {dockerfile}: {e}")
    # deriva linhas lógicas: remove comentários/vazias e junta continuações (`\\`)
    logical: list[str] = []
    buf = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.endswith("\\"):
            buf += line[:-1].strip() + " "
            continue
        logical.append(buf + line)
        buf = ""
    if buf.strip():
        logical.append(buf.strip())
    allowed = ", ".join(VERIFIER_CONTEXT_FILES)
    for line in logical:
        parts = line.split()
        if not parts or parts[0].upper() not in ("COPY", "ADD"):
            continue
        args = [p for p in parts[1:] if not p.startswith("--")]
        if len(args) < 2:
            raise SystemExit(f"{task_dir.name}: COPY/ADD malformado em tests/Dockerfile: {line!r}")
        for src in args[:-1]:  # último argumento é o destino
            if src not in VERIFIER_CONTEXT_FILES:
                raise SystemExit(
                    f"{task_dir.name}: tests/Dockerfile copia {src!r}, mas o build context do "
                    f"verifier só contém {allowed} (copiados por run_deepsw.py) — o build "
                    f"quebraria. Ajuste tests/Dockerfile ou o runner.")


def _docker_client():
    import docker
    return docker.from_env()


def _exec(container, cmd: str, workdir: str = "/app", timeout: int = 300) -> tuple[int, str]:
    code, out = container.exec_run(["bash", "-lc", cmd], workdir=workdir, demux=False)
    text = out.decode("utf-8", "replace") if isinstance(out, bytes) else str(out)
    return int(code), text[-16000:]


def _load_task(task_dir: Path) -> dict:
    with open(task_dir / "task.toml", "rb") as f:
        t = tomllib.load(f)
    env = t.get("environment", {})
    meta = t.get("metadata", {})
    agent = t.get("agent", {})
    return {
        "task_id": task_dir.name,
        "image": env.get("docker_image"),
        "base_commit": meta.get("base_commit_hash"),
        "language": meta.get("language", "?"),
        "title": meta.get("display_title", ""),
        "agent_timeout": float(agent.get("timeout_sec", 10800)),
        "dir": task_dir,
    }


def run_task(client, task: dict, model: str, base_url: str, extra_params: dict,
             ctx_limit: int, out_dir: Path, agent_timeout: float, oracle: bool,
             comp_cfg: dict) -> dict:
    task_id = task["task_id"]
    task_dir: Path = task["dir"]
    patches_dir = out_dir / "patches"
    patches_dir.mkdir(parents=True, exist_ok=True)
    verifier_dir = out_dir / f"verifier-{task_id}"
    verifier_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{task_id}] pull {task['image']} …", flush=True)
    try:
        client.images.pull(task["image"])
    except Exception as e:
        return {"task_id": task_id, "error": f"pull: {e}", "solved": False, "iq": 0.0,
                "wall_s": 0.0, "tokens_total": 0, "compactions": 0, "finish": "error"}

    cname = f"ab-deepsw-{task_id}"
    agent_c = client.containers.run(task["image"], "sleep infinity", detach=True,
                                    network_mode="none", name=cname)
    import time as _time
    t_start = _time.time()
    wall_tokens_p = wall_tokens_c = 0
    compactions = 0
    finish = "final"
    try:
        if oracle:
            sol = (task_dir / "solution/solution.patch").read_text()
            code, out = _exec(agent_c, "cat > /tmp/sol.patch <<'DEEPSOL_EOF'\n" + sol + "DEEPSOL_EOF\ngit apply /tmp/sol.patch")
            if code != 0:
                return {"task_id": task_id, "error": f"oracle apply: {out}", "solved": False,
                        "iq": 0.0, "wall_s": 0.0, "tokens_total": 0, "compactions": 0,
                        "finish": "error"}
        else:
            instruction = (task_dir / "instruction.md").read_text()
            system = (SYSTEM_DEFAULT + "\n\nThe repository is at /app. "
                      "You have no network access. Commit is NOT needed — the harness commits for you.")
            chat = chat_tools_fn(base_url, timeout=900)

            # issue #3: sumarização via o próprio modelo (pi-style), mesmo padrão de
            # OpenAIChatPolicy.summarizer em run_gauntlet_policy.py. Os tokens de
            # prompt/completion da sumarização contam para os tokens do episódio;
            # o usage também segue no tuple para o CompactionEvent.summary_tokens.
            # Falha do chat => compact() cai no truncamento determinístico.
            sum_tokens_p = 0
            sum_tokens_c = 0

            def summarizer(text: str):
                nonlocal sum_tokens_p, sum_tokens_c
                msg, usage = chat([{"role": "user", "content": text}],
                                  model=model, **(extra_params or {}))
                sum_tokens_p += usage.get("prompt_tokens", 0)
                sum_tokens_c += usage.get("completion_tokens", 0)
                return (msg.get("content") or ""), usage

            compaction = CompactionPolicy(
                ctx_limit,
                reserve=comp_cfg.get("reserve", 32_000),
                keep_recent=comp_cfg.get("keep_recent", 32_000),
                summarizer=summarizer,
            )

            def executor(cmd: str) -> tuple[str, bool]:
                code, out = _exec(agent_c, cmd, timeout=600)
                return (out or f"[no output, exit {code}]"), False

            res = react_loop(chat, model, system, instruction, executor, compaction,
                             max_steps=200, extra_params=extra_params,
                             deadline_s=agent_timeout)
            wall_tokens_p = res["tokens_prompt"] + sum_tokens_p
            wall_tokens_c = res["tokens_completion"] + sum_tokens_c
            compactions = len(res["compaction_events"])
            finish = res["finish"]
            print(f"[{task_id}] agente: finish={finish} steps={res['steps']} "
                  f"tokens={wall_tokens_p + wall_tokens_c} compactações={compactions}", flush=True)

        # collect: commit + diff base..HEAD => model.patch (SEM truncar — patch completo)
        _exec(agent_c, "git config --global user.email agent@bench && "
                       "git config --global user.name agent && "
                       "git add -A && git commit -qm 'agent work' || true")
        code, diff_out = agent_c.exec_run(
            ["bash", "-lc", f"git diff --binary {task['base_commit']} HEAD"],
            workdir="/app", demux=False)
        patch = diff_out.decode("utf-8", "replace") if isinstance(diff_out, bytes) else str(diff_out)
        if int(code) != 0:
            return {"task_id": task_id, "error": f"collect: {patch[:500]}", "solved": False, "iq": 0.0,
                    "wall_s": 0.0, "tokens_total": 0, "compactions": compactions, "finish": "error"}
        (patches_dir / f"{task_id}.patch").write_text(patch)
        (verifier_dir / "artifacts").mkdir(parents=True, exist_ok=True)
        (verifier_dir / "artifacts" / "model.patch").write_text(patch)

        # verificador separado: imagem da task + testes + model.patch embutido na imagem
        # (sem bind mount: o daemon resolveria caminho do host, não do container bench)
        import shutil as _shutil
        import tempfile as _tempfile
        from pathlib import Path as _Path2
        vtag = f"ab-deepsw-verifier-{task_id}"
        with _tempfile.TemporaryDirectory() as td:
            tdp = _Path2(td)
            for _f in VERIFIER_CONTEXT_FILES:
                _shutil.copy2(task_dir / "tests" / _f, tdp / _f)
            (tdp / "artifacts").mkdir()
            (tdp / "artifacts" / "model.patch").write_text(patch)
            _dockerfile = (task_dir / "tests" / "Dockerfile").read_text()
            _dockerfile += "\nCOPY artifacts/model.patch /logs/artifacts/model.patch\n"
            (tdp / "Dockerfile").write_text(_dockerfile)
            client.images.build(path=td, tag=vtag, rm=True)
        vrun = client.containers.run(vtag, ["bash", "/tests/test.sh"], detach=True,
                                     network_mode="none")
        try:
            status = vrun.wait(timeout=1800)
        except Exception:
            vrun.kill()
            status = {"StatusCode": -1}
        # busca /logs/verifier via API (bind mount apontaria p/ caminho do guest, não do container)
        import io
        import tarfile
        from pathlib import Path as _P
        log_dir = verifier_dir / "verifier"
        log_dir.mkdir(parents=True, exist_ok=True)
        try:
            bits, _stat = vrun.get_archive("/logs/verifier")
            with tarfile.open(fileobj=io.BytesIO(b"".join(bits))) as tf:
                for member in tf.getmembers():
                    if member.isfile():
                        src = tf.extractfile(member)
                        if src:
                            (log_dir / _P(member.name).name).write_bytes(src.read())
        except Exception as e:
            print(f"[{task_id}] falha ao buscar logs do verifier: {e}", flush=True)
        reward_file = log_dir / "reward.json"
        reward_txt = log_dir / "reward.txt"
        reward = None
        if reward_file.exists():
            d = json.loads(reward_file.read_text())
            reward = float(d.get("reward", 0))
        elif reward_txt.exists():
            reward = float(reward_txt.read_text().strip() or -1)
        solved = bool(reward and reward > 0.5)
        print(f"[{task_id}] verifier: exit={status.get('StatusCode')} reward={reward} "
              f"solved={solved}", flush=True)
        return {"task_id": task_id, "solved": solved, "iq": float(reward or 0.0),
                "wall_s": round(_time.time() - t_start, 1),
                "tokens_total": wall_tokens_p + wall_tokens_c, "compactions": compactions,
                "finish": finish, "language": task["language"]}
    finally:
        try:
            agent_c.remove(force=True)
        except Exception:
            pass
        for img in (task["image"], f"ab-deepsw-verifier-{task_id}"):
            try:
                client.images.remove(img, force=True)
            except Exception:
                pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="chrizzn")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--tasks", default=str(REPO_ROOT / "config/tasks/deepsw.yaml"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--agent-timeout", type=float, default=3600,
                    help="teto de wall-clock do agente por task (s); default 3600")
    ap.add_argument("--oracle", action="store_true", help="aplica solution.patch em vez de rodar o modelo")
    ap.add_argument("--dry-run", action="store_true", help="só valida seleção")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load((REPO_ROOT / "config/models.yaml").read_text())
    mc = cfg["models"].get(args.model, {})
    base_url = args.base_url or mc.get("base_url")
    if not base_url and not args.oracle:
        raise SystemExit("--base-url ou modelo em config/models.yaml é necessário")
    comp = cfg.get("compaction", {})

    pinned = yaml.safe_load(Path(args.tasks).read_text())["tasks"]
    if isinstance(pinned, dict):  # tolera comentários inline mal formados
        pinned = list(pinned)
    pinned = [str(p).split("#")[0].strip() for p in pinned]
    if args.limit:
        pinned = pinned[: args.limit]

    tasks = []
    for tid in pinned:
        td = DEEPSWE_ROOT / "tasks" / tid
        if not (td / "task.toml").exists():
            raise SystemExit(f"task não encontrada: {td}")
        _validate_verifier_dockerfile(td)  # issue #5: falha cedo, antes de pull/build
        tasks.append(_load_task(td))
    print(f"seleção: {len(tasks)} tasks — "
          f"{[(t['task_id'], t['language']) for t in tasks]}")
    if args.dry_run:
        return

    out_dir = Path(args.out) if args.out else REPO_ROOT / "results" / args.model / "deepswe" / \
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx_limit = _ctx_limit(base_url, mc.get("model") or None,
                           fallback=mc.get("ctx_limit")) if base_url and not args.oracle else 0
    if ctx_limit:
        print(f"ctx_limit lido de {base_url}: {ctx_limit}")
    client = _docker_client()

    episodes = []
    for t in tasks:
        r = run_task(client, t, mc.get("model", ""), base_url or "",
                     mc.get("request_params") or {}, ctx_limit, out_dir,
                     args.agent_timeout, args.oracle, comp)
        r.update({"bench": "deepswe", "model": args.model})
        episodes.append(r)

    ep_path = out_dir / "episodes.jsonl"
    with ep_path.open("w") as f:
        for e in episodes:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"episodes.jsonl: {ep_path}")
    for e in episodes:
        print(f"  {e['task_id']}: solved={e.get('solved')} iq={e.get('iq')} "
              f"tokens={e.get('tokens_total')} finish={e.get('finish')}")


if __name__ == "__main__":
    main()