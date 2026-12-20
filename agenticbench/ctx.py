"""Leitura do limite de contexto de endpoints OpenAI-compatible (`/v1/models`).

Extraido de scripts/run_deepsw.py e scripts/run_gauntlet_policy.py (era `_ctx_limit`
duplicado nos dois). Um endpoint pode servir mais de um modelo: quando `model` é
informado, a entry de `/v1/models` cujo `id` casa é a selecionada; sem match (ou
sem `model`), cai na primeira entry — comportamento antigo.

Chaves aceitas para o limite, nesta ordem: `max_model_len`, `n_ctx` (top-level da
entry) e `metadata.n_ctx`. Sem nenhuma delas, `SystemExit` (falha alta — o bench
precisa do ctx real do serving, não de chute).
"""

from __future__ import annotations

import json
import urllib.request


def ctx_limit(base_url: str, model: str | None = None, timeout: int = 30) -> int:
    """Lê o limite de contexto de ``base_url`` via GET ``/v1/models``.

    Seleciona a entry pelo `id` == ``model`` quando disponível; senão a primeira
    entry. Levanta ``SystemExit`` se não houver entries ou nenhum limite legível.
    """
    req = urllib.request.Request(base_url.rstrip("/") + "/models")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    entries = d.get("data") or []
    if not entries:
        raise SystemExit(f"/v1/models sem entries em {base_url}")
    m = entries[0]
    if model:
        for entry in entries:
            if entry.get("id") == model:
                m = entry
                break
    for key in ("max_model_len", "n_ctx"):
        v = m.get(key)
        if isinstance(v, int):
            return v
    meta = m.get("metadata") or {}
    if isinstance(meta.get("n_ctx"), int):
        return meta["n_ctx"]
    raise SystemExit(f"não achei limite de contexto em /v1/models: {m}")