.PHONY: test docker-build docker-test docker-smoke

test:
	python3 -m unittest discover -s tests -v

docker-build:
	docker build -t agentic-bench .

docker-test: docker-build
	docker run --rm --network host agentic-bench

docker-smoke: docker-build
	docker run --rm --network host -v $(PWD)/results:/work/results agentic-bench \
		python3 scripts/smoke_chrizzn.py --base-url $(or $(BASE_URL),http://192.168.0.100:5000/v1)