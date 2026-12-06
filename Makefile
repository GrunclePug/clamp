include config.mk

.PHONY: all build build-cli run test fmt fmt-check lint vuln ci clean sweep install uninstall

all: build

build: sweep
	$(CARGO) build --release --locked

build-cli: sweep
	$(CARGO) build --release --locked --no-default-features

run: sweep
	$(CARGO) run -- $(ARGS)

test: sweep
	$(CARGO) test --workspace --all-targets --locked
	$(CARGO) test --workspace --doc --locked
	$(CARGO) test --no-default-features --all-targets --locked

fmt:
	$(CARGO) fmt --all

fmt-check:
	$(CARGO) fmt --all --check

lint: sweep
	$(CARGO) clippy --workspace --all-targets --locked -- -D warnings
	$(CARGO) clippy --no-default-features --all-targets --locked -- -D warnings

vuln:
	$(CARGO) audit

ci: fmt-check lint test vuln

clean:
	$(CARGO) clean

sweep:
	@size=$$(du -s --block-size=1G target 2>/dev/null | cut -f1); \
	if [ -n "$$size" ] && [ "$$size" -ge $(TARGET_MAX) ]; then \
		echo "target/ is $${size}G, sweeping workspace builds"; \
		$(CARGO) clean --workspace; \
		size=$$(du -s --block-size=1G target 2>/dev/null | cut -f1); \
		if [ -n "$$size" ] && [ "$$size" -ge $(TARGET_MAX) ]; then $(CARGO) clean; fi; \
	fi

install:
	install -Dm755 target/release/$(APP) $(DESTDIR)$(PREFIX)/bin/$(APP)

uninstall:
	$(RM) $(DESTDIR)$(PREFIX)/bin/$(APP)
