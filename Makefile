.PHONY: test docker-build docker-test docker-smoke docker-gauntlet docker-deepsw

test:
	python3 -m unittest discover -s tests -v

docker-build:
	docker build -t agentic-bench .

docker-test: docker-build
	docker run --rm --network host agentic-bench

docker-smoke: docker-build
	docker run --rm --network host -v $(PWD)/results:/work/results agentic-bench \
		python3 scripts/smoke_chrizzn.py --base-url $(or $(BASE_URL),http://192.168.0.100:5000/v1)

# gauntlet precisa do socket do daemon rootless do guest + fonte do gauntlet-bench
GAUNTLET_DOCKER_FLAGS = -e DOCKER_HOST=unix:///run/user/1000/docker.sock \
	-v /run/user/1000/docker.sock:/run/user/1000/docker.sock \
	-v $(PWD)/.cache/gauntlet-bench:/work/.cache/gauntlet-bench:ro \
	-v $(PWD)/results:/work/results

docker-gauntlet: docker-build
	docker run --rm --network host $(GAUNTLET_DOCKER_FLAGS) agentic-bench \
		python3 scripts/run_gauntlet_policy.py $(ARGS)

# deepsw: socket docker rootless + fonte das tasks (imagens vêm do ECR público)
DEEPSW_DOCKER_FLAGS = -e DOCKER_HOST=unix:///run/user/1000/docker.sock \
	-v /run/user/1000/docker.sock:/run/user/1000/docker.sock \
	-v $(PWD)/.cache/deep-swe:/work/.cache/deep-swe:ro \
	-v $(PWD)/results:/work/results

docker-deepsw: docker-build
	docker run --rm --network host $(DEEPSW_DOCKER_FLAGS) agentic-bench \
		python3 scripts/run_deepsw.py $(ARGS)