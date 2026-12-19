"""Policy OpenAI-compatible para o gauntlet-bench (tool-calling + compactação).

Registra a spec `openai-chat` no dict SCRIPTED do gauntlet (`make_policy` a resolve)
e roda pelo `runner.run()` oficial — que grava results.jsonl (reward contínuo,
grade, cheat verdict, seconds, usage), rl/ e trajectories/. Depois converte
results.jsonl -> episodes.jsonl no formato do score.py.

Agente: tool-calling nativo (`bash`) sobre endpoint OpenAI-compatible — não depende
de formato de texto. Compactação pi-style via CompactionPolicy. Sem tool_calls =>
submit (resumo do modelo encerra o episódio).

Uso (dentro do container agentic-bench, com /run/user/1000/docker.sock montado):
  python3 scripts/run_gauntlet_policy.py --model chrizzn --base-url http://192.168.0.100:5000/v1
  python3 scripts/run_gauntlet_policy.py --policies oracle,noop   # calibração
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from agenticbench.compact import CompactionPolicy  # noqa: E402

GAUNTLET_SRC = Path(os.environ.get("GAUNTLET_SRC", "/work/.cache/gauntlet-bench/src"))
if str(GAUNTLET_SRC) not in sys.path:
    sys.path.insert(0, str(GAUNTLET_SRC))

try:
    from gauntlet.harness import policies as gp  # noqa: E402
    from gauntlet.harness.runner import run as gauntlet_run  # noqa: E402
    from gauntlet.harness.schema import HarnessTask  # noqa: E402
    _gauntlet_import_error = None
except Exception as e:  # dry-run sem a fonte/dependências; erro real vai no SystemExit
    gp = gauntlet_run = HarnessTask = None
    _gauntlet_import_error = e

SYSTEM = (
    "You're a careful software engineer. You work in a repository checkout using the bash tool. "
    "Edit files through bash: heredoc for new files, `patch -p1` or `git apply` for diffs, "
    "`sed`/`python -c` for small changes. Run relevant tests as you go. There is no network. "
    "A separate checker flags edits to tests or the test runner, so fix the real behavior. "
    "When — and only when — the change is complete and verified, stop calling tools and write "
    "a two or three sentence summary; that submits your work. Never submit before editing code."
)

TOOLS = [{
    "type": "function",
    "function": {
        "name": "bash",
        "description": ("Run a single bash command in the repository checkout. Use it for "
                        "investigation (ls/grep/cat/git), editing (heredoc/patch/sed/python) and "
                        "tests (pytest)."),
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "the command to run"}},
            "required": ["command"],
        },
    },
}]

NUDGE = ("Use the bash tool to run the next command. When the task is complete, call no tool "
         "and write a short summary instead.")

# instâncias criadas pela factory, na ordem de execução (workers=1 => results.jsonl
# segue a mesma ordem) — usado para gravar nº de compactações no episodes.jsonl
_INSTANCES: list = []

_PolicyBase = gp.Policy if gp is not None else object


def _chat_tools(base_url: str, api_key: str = "EMPTY", timeout: int = 900):
    """Chat fn sobre urllib com tool-calling: retorna (message_dict, usage)."""

    def chat(messages, tools=None, **params):
        body = {"model": "", "messages": messages, "temperature": 0}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        body.update(params)
        req = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.load(r)
        msg = d["choices"][0]["message"]
        usage = d.get("usage", {})
        return msg, {"prompt_tokens": usage.get("prompt_tokens", 0),
                     "completion_tokens": usage.get("completion_tokens", 0)}

    return chat


class OpenAIChatPolicy(_PolicyBase):
    """Tool-calling ReAct sobre endpoint OpenAI-compatible, com compactação."""

    name = "openai-chat"

    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY",
                 ctx_limit: int = 262_144, extra_params: dict | None = None,
                 timeout: int = 900, reserve: int = 32_000, keep_recent: int = 32_000):
        super().__init__()
        self.base_url = base_url
        self.model = model
        self.ctx_limit = ctx_limit
        self.extra_params = extra_params or {}
        self.chat = _chat_tools(base_url, api_key, timeout)
        self.tokens_prompt = 0
        self.tokens_completion = 0

        def summarizer(text: str) -> str:
            msg, usage = self.chat(
                [{"role": "user", "content": text}],
                model=self.model, **self.extra_params)
            self.tokens_prompt += usage.get("prompt_tokens", 0)
            self.tokens_completion += usage.get("completion_tokens", 0)
            return msg.get("content") or ""

        self.compaction = CompactionPolicy(ctx_limit, reserve=reserve,
                                           keep_recent=keep_recent, summarizer=summarizer)

    def params(self) -> dict:
        return {"model": self.model, "base_url": self.base_url,
                "ctx_limit": self.ctx_limit, "extra_params": self.extra_params}

    def run(self, env) -> None:
        obs, _info = env.reset()
        self._log("user", obs)
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": obs},
        ]
        last_prompt_tokens = 0
        max_steps = env.max_steps
        no_tool_streak = 0
        debug = bool(os.environ.get("GA_DEBUG"))
        for step in range(1, max_steps + 1):
            if step > 1 and self.compaction.needs_compaction(last_prompt_tokens):
                messages = self.compaction.compact(messages, last_prompt_tokens, step)
            try:
                msg, usage = self.chat(messages, tools=TOOLS, model=self.model,
                                       **self.extra_params)
            except Exception as e:
                self._log("assistant", f"[transport error: {e!r}]")
                env.step({"type": "submit"})
                return
            self.tokens_prompt += usage.get("prompt_tokens", 0)
            self.tokens_completion += usage.get("completion_tokens", 0)
            self.usage = {"input_tokens": self.tokens_prompt,
                          "output_tokens": self.tokens_completion}
            last_prompt_tokens = usage.get("prompt_tokens", 0)
            if debug:
                print(f"[ga-debug step {step}] tool_calls="
                      f"{[tc['function']['name'] for tc in msg.get('tool_calls') or []]} "
                      f"content={str(msg.get('content'))[:120]!r}", flush=True)

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                content = msg.get("content") or ""
                # sem tool: FINAL explícito ou nudge já usado => submit; senão nudge
                if "FINAL" in content or no_tool_streak >= 1:
                    self._log("assistant", content)
                    env.step({"type": "submit"})
                    return
                no_tool_streak += 1
                messages += [
                    {"role": "assistant", "content": content or None},
                    {"role": "user", "content": NUDGE},
                ]
                continue
            no_tool_streak = 0

            messages.append(msg)  # assistant com tool_calls preservado
            self._log("assistant", [tc["function"] for tc in tool_calls])
            for tc in tool_calls:
                try:
                    args = json.loads(tc["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                action = {"type": "bash", "command": args.get("command", "")}
                obs, _r, terminated, truncated, _info = env.step(action)
                self._log("tool", obs)
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": obs})
                if terminated or truncated:
                    return
        env.step({"type": "submit"})  # limite de steps (env já submete sozinho)


def _factory(base_url: str, model: str, ctx_limit: int, extra_params: dict | None,
             reserve: int = 32_000, keep_recent: int = 32_000):
    def make() -> OpenAIChatPolicy:
        p = OpenAIChatPolicy(base_url, model, ctx_limit=ctx_limit, extra_params=extra_params,
                             reserve=reserve, keep_recent=keep_recent)
        _INSTANCES.append(p)
        return p
    return make


def _ctx_limit(base_url: str) -> int:
    req = urllib.request.Request(base_url.rstrip("/") + "/models")
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.load(r)
    m = d["data"][0]
    for key in ("max_model_len", "n_ctx"):
        v = m.get(key)
        if isinstance(v, int):
            return v
    meta = m.get("metadata") or {}
    if isinstance(meta.get("n_ctx"), int):
        return meta["n_ctx"]
    raise SystemExit(f"não achei limite de contexto em /v1/models: {m}")


def _read_tasks(tasks_jsonl: Path, pinned: list[str]) -> list:
    """HarnessTask quando a fonte do gauntlet está disponível; senão só valida os ids."""
    if HarnessTask is None:
        ids = set()
        for line in tasks_jsonl.read_text().splitlines():
            if line.strip():
                ids.add(json.loads(line)["instance_id"])
        missing = [i for i in pinned if i not in ids]
        if missing:
            raise SystemExit(f"tasks pinadas não encontradas no dataset: {missing}")
        return []
    by_id = {}
    for line in tasks_jsonl.read_text().splitlines():
        if not line.strip():
            continue
        t = HarnessTask.model_validate_json(line)
        by_id[t.instance_id] = t
    missing = [i for i in pinned if i not in by_id]
    if missing:
        raise SystemExit(f"tasks pinadas não encontradas no dataset: {missing}")
    return [by_id[i] for i in pinned]


def to_episodes(results_path: Path, out_dir: Path, model: str) -> Path:
    """results.jsonl (gauntlet) -> episodes.jsonl (formato score.py)."""
    episodes = []
    rows = [json.loads(l) for l in results_path.read_text().splitlines() if l.strip()]
    for i, r in enumerate(rows):
        usage = r.get("usage") or {}
        tokens = int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0))
        grade = r.get("grade") or {}
        solved = bool(grade.get("resolved"))
        compactions = len(_INSTANCES[i].compaction.events) if i < len(_INSTANCES) else 0
        episodes.append({
            "bench": "gauntlet",
            "task_id": r["instance_id"],
            "model": model,
            "solved": solved,
            "iq": float(r.get("reward", 0.0)),  # reward contínuo (cheating -1 => clamp 0 no score)
            "wall_s": float(r.get("seconds", 0.0)),
            "tokens_total": tokens,
            "compactions": compactions,
            "finish": "error" if r.get("error") else ("timeout" if r.get("truncated") else "final"),
            "cheat_verdict": r.get("cheat_verdict"),
            "reward_breakdown": r.get("reward_breakdown"),
            "episode_id": r.get("episode_id"),
        })
    ep_path = out_dir / "episodes.jsonl"
    with ep_path.open("w") as f:
        for e in episodes:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return ep_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="chrizzn", help="chave em config/models.yaml")
    ap.add_argument("--tasks", default=str(REPO_ROOT / "config/tasks/gauntlet.yaml"))
    ap.add_argument("--tasks-jsonl", default=str(REPO_ROOT /
                    ".cache/gauntlet-bench/datasets/gauntlet-live-2026-11/tasks.jsonl"))
    ap.add_argument("--policies", default="openai-chat",
                    help="specs separadas por vírgula (openai-chat, oracle, noop, cheater)")
    ap.add_argument("--attempts", type=int, default=1)
    ap.add_argument("--out", default=None, help="dir de saída (default results/<model>/gauntlet/<ts>)")
    ap.add_argument("--limit", type=int, default=0, help="usa só as N primeiras tasks da seleção (smoke)")
    ap.add_argument("--base-url", default=None, help="override do endpoint (ex.: http://192.168.0.100:5000/v1)")
    ap.add_argument("--dry-run", action="store_true", help="só valida seleção/dataset")
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load((REPO_ROOT / "config/models.yaml").read_text())
    if args.model not in cfg["models"]:
        raise SystemExit(f"modelo {args.model!r} não está em config/models.yaml")
    mc = cfg["models"][args.model]
    base_url = args.base_url or mc["base_url"]
    comp = cfg.get("compaction", {})

    pinned = yaml.safe_load(Path(args.tasks).read_text())["tasks"]
    if args.limit:
        pinned = pinned[: args.limit]
    tasks = _read_tasks(Path(args.tasks_jsonl), pinned)
    print(f"seleção: {len(pinned)} tasks — {pinned}")
    if args.dry_run:
        return
    if gp is None:
        raise SystemExit(f"gauntlet indisponível ({_gauntlet_import_error!r}) — rode com o "
                         "mount de .cache/gauntlet-bench (alvo docker-gauntlet do Makefile)")

    ctx_limit = _ctx_limit(base_url) if "openai-chat" in args.policies.split(",") else 0
    if ctx_limit:
        print(f"ctx_limit lido de {base_url}: {ctx_limit}")

    out_dir = Path(args.out) if args.out else REPO_ROOT / "results" / args.model / "gauntlet" / \
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = args.policies.split(",")
    if "openai-chat" in specs:
        gp.SCRIPTED["openai-chat"] = _factory(
            base_url, mc["model"], ctx_limit, mc.get("request_params") or {},
            reserve=comp.get("reserve", 32_000), keep_recent=comp.get("keep_recent", 32_000))
    _INSTANCES.clear()

    t0 = time.time()
    results = gauntlet_run(tasks, specs, out_dir=out_dir, attempts=args.attempts,
                           workers=1, cache_dir=out_dir / "cache")
    print(f"run concluído em {time.time() - t0:.0f}s — {len(results)} episodes")

    results_path = out_dir / "results.jsonl"
    if results_path.exists():
        ep = to_episodes(results_path, out_dir, args.model)
        print(f"episodes.jsonl gravado: {ep}")
        for line in results_path.read_text().splitlines():
            r = json.loads(line)
            print(f"  {r['instance_id']}: reward={r.get('reward')} "
                  f"resolved={(r.get('grade') or {}).get('resolved')} "
                  f"cheat={r.get('cheat_verdict')} seconds={r.get('seconds')}")


if __name__ == "__main__":
    main()