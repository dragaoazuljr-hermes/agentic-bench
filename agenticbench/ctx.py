"""Leitura do limite de contexto de endpoints OpenAI-compatible (`/v1/models`).

Extraido de scripts/run_deepsw.py e scripts/run_gauntlet_policy.py (era `_ctx_limit`
duplicado nos dois). Um endpoint pode servir mais de um modelo: quando `model` é
informado, a entry de `/v1/models` cujo identificador casa é a selecionada; sem
match (ou sem `model`), cai na primeira entry — comportamento antigo.

Dois shapes são aceitos: OpenAI (`d["data"]`, identificador `id`) e Ollama
(`d["models"]`, identificador `name` ou `model` — ex.: endpoint Muse, que serve
chat/completions OpenAI-style mas lista modelos em formato Ollama).

Chaves aceitas para o limite, nesta ordem: `max_model_len`, `n_ctx` (top-level da
entry) e `metadata.n_ctx`. Sem nenhuma delas (ou sem entries), `SystemExit` — a
não ser que `fallback` seja informado (ctx_limit documentado em
config/models.yaml), caso em que o fallback é retornado no lugar de sair.
"""

from __future__ import annotations

import json
import urllib.request


def ctx_limit(base_url: str, model: str | None = None, timeout: int = 30,
              fallback: int | None = None) -> int:
    """Lê o limite de contexto de ``base_url`` via GET ``/v1/models``.

    Aceita os shapes OpenAI (``data``/``id``) e Ollama (``models``/``name`` ou
    ``model``). Seleciona a entry cujo identificador casa com ``model`` quando
    disponível; senão a primeira entry. Se não houver entries ou nenhum limite
    legível: retorna ``fallback`` quando informado (ctx_limit documentado em
    config/models.yaml); senão levanta ``SystemExit``.
    """
    req = urllib.request.Request(base_url.rstrip("/") + "/models")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    entries = d.get("data") or d.get("models") or []
    if not entries:
        if fallback is not None:
            return fallback
        raise SystemExit(f"/v1/models sem entries em {base_url}")
    m = entries[0]
    if model:
        for entry in entries:
            if any(entry.get(k) == model for k in ("id", "name", "model")):
                m = entry
                break
    for key in ("max_model_len", "n_ctx"):
        v = m.get(key)
        if isinstance(v, int):
            return v
    meta = m.get("metadata") or {}
    if isinstance(meta.get("n_ctx"), int):
        return meta["n_ctx"]
    if fallback is not None:
        return fallback
    raise SystemExit(f"não achei limite de contexto em /v1/models: {m}")