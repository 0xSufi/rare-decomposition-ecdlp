PYTHON ?= python3

.PHONY: all check decomposition-check compact-check clean distclean

all: decomposition-check compact-check

check: decomposition-check compact-check

decomposition-check:
	$(MAKE) -C decomposition check PYTHON=$(PYTHON)

compact-check:
	$(MAKE) -C compact-struct check

clean:
	$(MAKE) -C compact-struct clean

distclean: clean
	rm -rf decomposition/build
