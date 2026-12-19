# agentic-bench — tudo roda aqui dentro; a máquina host não precisa de nada instalado.
# Uso:
#   docker build -t agentic-bench .
#   docker run --rm --network host agentic-bench            # unit tests
#   docker run --rm --network host -v $PWD/results:/work/results agentic-bench \
#       python3 scripts/smoke_chrizzn.py --base-url http://192.168.0.100:5000/v1
FROM python:3.13-slim

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work
COPY pyproject.toml README.md ./
COPY agenticbench/ agenticbench/
COPY scripts/ scripts/
COPY config/ config/
COPY tests/ tests/
COPY Makefile ./

RUN pip install --no-cache-dir -e . 2>/dev/null || pip install --no-cache-dir pyyaml pyarrow
# gauntlet pinado no commit do clone em .cache (mesmo schema dos datasets);
# puxa docker/httpx/pydantic/tree-sitter. O socket do daemon rootless do guest
# é montado em runtime (alvo docker-gauntlet do Makefile).
RUN pip install --no-cache-dir "git+https://github.com/abhishekcpp007/gauntlet-bench@dc2abd00442c712a0e60c0948fa933cdc1ed2479"

CMD ["python3", "-m", "unittest", "discover", "-s", "tests", "-v"]