CAP ?= example
ENGINE_ID = $(if $(filter fridge_hook,$(CAP)),fridge,$(CAP))
IMAGE = ghcr.io/rammp-org/rammp-kitchen-capability-engines/$(CAP)
TAG ?= dev
ROS_DOMAIN_ID ?= 0
# The pinned images' Cyclone config caps a host at 10 DDS participants, and
# a full robot stack already uses more. Layer ParticipantIndex none on top of
# it (no cap). Drop once images are built on a rammp-base that sets none.
DDS_ENV = -e CYCLONEDDS_URI='file:///etc/cyclonedds/config.xml,<Discovery><ParticipantIndex>none</ParticipantIndex></Discovery>'
SHEPPY = sheppy @ git+https://github.com/rammp-org/sheppy@main
# STANDALONE=1 runs without the orchestrator; MOCK=1 skips hardware.
STANDALONE ?= 0
MOCK ?= 0
LAUNCH_ARGS = use_orchestrator:=$(if $(filter 1,$(STANDALONE)),false,true) \
	mock:=$(if $(filter 1,$(MOCK)),true,false)
ACTION ?=
PARAMS ?= {}

.PHONY: new build run action check smoke lint test test-arm sync-chair sync-ui-tools

# Start a capability from the example: make new CAP=button_press
new:
	@test ! -e capabilities/$(CAP) || (echo "capabilities/$(CAP) already exists" && exit 1)
	cp -r capabilities/example capabilities/$(CAP)
	cd capabilities/$(CAP) && mv example $(CAP) && mv resource/example resource/$(CAP) \
		&& mv launch/example.launch.py launch/$(CAP).launch.py
	grep -rl -i example capabilities/$(CAP) | xargs sed -i -e 's/example/$(CAP)/g' -e 's/Example/$(CAP)/g'
	printf '/capabilities/%s/  @%s\n' $(CAP) "$$(gh api user --jq .login 2>/dev/null || echo OWNER)" \
		>> .github/CODEOWNERS
	@echo "Created capabilities/$(CAP). Check the owner line in .github/CODEOWNERS."

build:
	docker build -f capabilities/$(CAP)/Dockerfile -t $(IMAGE):$(TAG) .

run:
	docker run --rm -it --network host --ipc host -e ROS_DOMAIN_ID=$(ROS_DOMAIN_ID) $(DDS_ENV) \
		$(IMAGE):$(TAG) ros2 launch $(CAP) $(CAP).launch.py $(LAUNCH_ARGS)

# Send one action to a running capability, as the orchestrator would:
#   make action CAP=example ACTION=count PARAMS='{"to": 5}'
action:
	docker run --rm --network host --ipc host -e ROS_DOMAIN_ID=$(ROS_DOMAIN_ID) $(DDS_ENV) \
		$(IMAGE):$(TAG) ros2 action send_goal --feedback /$(ENGINE_ID)/execute_action \
		rammp_orchestrator_interfaces/action/ExecuteAction \
		'{engine_id: $(ENGINE_ID), action_id: $(ACTION), params_json: "$(subst ",\",$(PARAMS))"}'

check: test
	uv run --no-project --with pyyaml --with "$(SHEPPY)" python3 scripts/check_capabilities.py

FRIDGE_HOOK_OFFLINE_TESTS = $(wildcard capabilities/fridge_hook/test/test_fridge_hook_fragment.py \
                                      capabilities/fridge_hook/test/test_fridge_hook_ui_*.py)
test:
	PYTHONPATH=$(CURDIR)/capabilities/fridge_hook:$$PYTHONPATH \
		uv run --no-project --with pyyaml --with pytest python3 -m pytest -q tests --ignore=tests/arm $(FRIDGE_HOOK_OFFLINE_TESTS)

smoke:
	uv run --no-project --with pyyaml python3 scripts/smoke.py $(CAP) $(IMAGE):$(TAG)

lint:
	pre-commit run --all-files

# self.arm tests, in an x86 ROS 2 Humble image with the repo mounted at /repo (edits need
# no rebuild). Directories that do not exist yet are skipped. ARGS replaces the paths:
#   make test-arm ARGS=tests/arm/test_sim.py -k golden
# ARM_TEST_BUILD=0 reuses an already built image. ARM_TEST_DOCKER_ARGS can
# pass a read-only dataset mount for offline replay tests.
# ARM_CMD replaces pytest with another command in the same container:
#   make test-arm ARM_CMD='python3 /repo/scripts/compare_models.py'
ARM_CMD ?= python3 -m pytest -q -p no:cacheprovider $(or $(ARGS),$(ARM_TEST_DIRS))
ARM_TEST_IMAGE = rammp-arm-test:dev
ARM_TEST_DIRS = $(wildcard capability_engine/test tests/arm capabilities/fridge_hook/test)
ARM_TEST_BUILD ?= 1
test-arm:
ifeq ($(ARM_TEST_BUILD),1)
	docker build -f docker/test.Dockerfile -t $(ARM_TEST_IMAGE) docker
endif
	docker run --rm --user $$(id -u):$$(id -g) -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
		-e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
		-e PYTHONPATH=/repo/capability_engine:/repo/shared/door_common:/repo/shared/capability_ui:/repo/capabilities/microwave:/repo/capabilities/fridge:/repo/capabilities/fridge_hook \
		-v $(CURDIR):/repo $(ARM_TEST_DOCKER_ARGS) $(ARM_TEST_IMAGE) $(ARM_CMD)

# The chair and user boxes PyBullet checks, the same ones cuRobo plans around, copied into each
# package that checks them. Run this whenever rammp-deployments changes them or the demo robot
# changes (CHAIR_ROBOT=flatbot); chair/SOURCE records where they came from. The copies go away
# once the planner publishes its world (RAMMP-CuRobo#75).
CHAIR_REPO = rammp-org/rammp-deployments
CHAIR_ROBOT ?= gen_1_5
CHAIR_SRC = december_2026/config/robots/$(CHAIR_ROBOT)/curobo
CHAIR_DIRS = shared/door_common/door_common/chair capabilities/place_container/place_container/chair \
	capabilities/fridge_peering_mode/fridge_peering_mode/chair
CHAIR_REF ?= dev
sync-chair:
	@set -e; sha=$$(gh api repos/$(CHAIR_REPO)/commits/$(CHAIR_REF) --jq .sha); \
	for d in $(CHAIR_DIRS); do \
		for l in platform seat person; do \
			gh api -H "Accept: application/vnd.github.raw" \
				"repos/$(CHAIR_REPO)/contents/$(CHAIR_SRC)/layer_mebot_$$l.yaml?ref=$$sha" \
				> $$d/layer_mebot_$$l.yaml; \
		done; \
		echo "$(CHAIR_REPO)@$$sha:$(CHAIR_SRC)" > $$d/SOURCE; \
		echo "$$d: $$(cat $$d/SOURCE)"; \
	done

# The demo's UI toolkit (rammp-org/ramms-demo-ui-tools, private), vendored as shared/ramms_ui_tools so
# an image builds in CI without a token for the private repo. Run this to take a newer version
# (UI_TOOLS_REF: a branch, tag or commit); SOURCE records the commit. Change the toolkit upstream.
UI_TOOLS_REPO = rammp-org/ramms-demo-ui-tools
UI_TOOLS_REF ?= main
UI_TOOLS_DIR = shared/ramms_ui_tools
sync-ui-tools:
	@set -e; sha=$$(gh api repos/$(UI_TOOLS_REPO)/commits/$(UI_TOOLS_REF) --jq .sha); \
	tmp=$$(mktemp -d); \
	gh api "repos/$(UI_TOOLS_REPO)/tarball/$$sha" > $$tmp/src.tar.gz; \
	tar -xzf $$tmp/src.tar.gz -C $$tmp --strip-components=1; \
	rm -rf $(UI_TOOLS_DIR)/ramms_ui_tools; \
	cp -R $$tmp/src/ramms_ui_tools $(UI_TOOLS_DIR)/ramms_ui_tools; \
	find $(UI_TOOLS_DIR)/ramms_ui_tools -name __pycache__ -prune -exec rm -rf {} +; \
	rm -rf $$tmp; \
	echo "$(UI_TOOLS_REPO)@$$sha:src/ramms_ui_tools" > $(UI_TOOLS_DIR)/SOURCE; \
	echo "$(UI_TOOLS_DIR): $$(cat $(UI_TOOLS_DIR)/SOURCE)"
