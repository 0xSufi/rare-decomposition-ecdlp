PYTHON ?= python
RSCRIPT ?= Rscript
PDFLATEX ?= pdflatex
BIBER ?= biber
BUILD := build
PAPER := rare-decomposition-ecdlp.pdf

.PHONY: all check oracle-benchmark coordinate-benchmark known-log-benchmark known-log-coordinate-benchmark s3-benchmark finite-field-benchmark elimination-benchmark split-elimination-benchmark compact-f4-benchmark signed-power-benchmark signed-window-benchmark signed-branch-benchmark root-propagation-benchmark norm-search-benchmark counted-power-benchmark s3-search-audit collision-benchmark clean distclean

all: $(PAPER)

.PHONY: incremental-sat-benchmark
$(PAPER): data/incremental_sat_benchmark_table.tex

.PHONY: sat-coverage-audit
$(PAPER): data/sat_coverage_audit_table.tex

.PHONY: algebraic-encoding-audit
$(PAPER): data/algebraic_encoding_audit_table.tex

.PHONY: decision-power-benchmark
$(PAPER): data/decision_power_benchmark_table.tex

.PHONY: eds-public-audit eds-bias-audit eds-gauge-audit eds-coordinate-character-audit interval-product-audit
$(PAPER): data/eds_bias_audit_table.tex data/interval_product_audit_table.tex

.PHONY: interval-norm-benchmark
$(PAPER): data/interval_norm_benchmark_table.tex

.PHONY: kernel-jet-audit torsion-lift-audit miller-jet-audit lang-fiber-audit miller-correlation-audit frobenius-label-audit trace-weight-degree-audit trace-weight-circuit-audit compact-interval-trace-audit compact-dual-residue-audit residue-contraction-audit deformation-primitive-audit
.PHONY: alternating-section-audit miller-character-bound fourier-phase-audit fourier-signal-audit division-spectrum-audit normalizer-residue-audit
.PHONY: shifted-normalizer-audit

.PHONY: kernel-norm-jet-benchmark
$(PAPER): data/kernel_norm_jet_benchmark_table.tex

data/toy_results.csv: scripts/toy_experiment.py
	$(PYTHON) scripts/toy_experiment.py --output $@

figures/complexity_map.pdf figures/work_balance.pdf figures/toy_validation.pdf: R/figures.R data/toy_results.csv
	$(RSCRIPT) R/figures.R

data/oracle_benchmark.csv data/oracle_benchmark_table.tex data/oracle_certificate.json data/oracle_instance.json &: scripts/benchmark_oracle.py scripts/relation_oracle.py scripts/toy_experiment.py
	$(PYTHON) scripts/benchmark_oracle.py --trials 5 --latex-table data/oracle_benchmark_table.tex

data/known_log_benchmark.csv data/known_log_benchmark_table.tex data/known_log_certificate.json data/known_log_instance.json &: scripts/benchmark_known_logs.py scripts/known_log_oracle.py scripts/relation_oracle.py scripts/toy_experiment.py
	$(PYTHON) scripts/benchmark_known_logs.py --trials 5

data/collision_benchmark.csv data/collision_benchmark.json data/collision_benchmark_table.tex data/collision_certificate.json data/collision_instance.json &: scripts/benchmark_collision.py scripts/collision_oracle.py scripts/relation_oracle.py scripts/toy_experiment.py
	$(PYTHON) scripts/benchmark_collision.py --trials 5

$(PAPER): paper.tex references.bib figures/complexity_map.pdf figures/work_balance.pdf figures/toy_validation.pdf data/oracle_benchmark_table.tex data/coordinate_benchmark_table.tex data/known_log_benchmark_table.tex data/s3_benchmark_table.tex data/finite_field_benchmark_table.tex data/elimination_benchmark_table.tex data/split_elimination_benchmark_table.tex data/signed_power_benchmark_table.tex data/signed_window_benchmark_table.tex data/signed_branch_benchmark_table.tex data/root_propagation_benchmark_table.tex data/norm_search_benchmark_table.tex data/counted_power_benchmark_table.tex data/s3_search_audit_table.tex data/collision_benchmark_table.tex
	mkdir -p $(BUILD)
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error -output-directory=$(BUILD) paper.tex
	$(BIBER) $(BUILD)/paper
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error -output-directory=$(BUILD) paper.tex
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error -output-directory=$(BUILD) paper.tex
	cp $(BUILD)/paper.pdf $@

check:
	$(PYTHON) -m unittest discover -s scripts -p 'test_*.py' -v
	$(PYTHON) scripts/check_secp256k1_reduction.py --trials 1000
	$(PYTHON) scripts/toy_experiment.py --trials 30 --output data/toy_results.csv

oracle-benchmark: data/oracle_benchmark.csv data/oracle_benchmark_table.tex data/oracle_certificate.json data/oracle_instance.json
	$(PYTHON) scripts/relation_oracle.py verify data/oracle_certificate.json

# Optional experiment: install requirements-coordinate.txt first. The saved
# table is shipped with the paper so a normal PDF build does not require Z3.
coordinate-benchmark:
	$(PYTHON) scripts/benchmark_coordinate_oracle.py --query-ms 1500
	$(PYTHON) scripts/coordinate_oracle.py data/coordinate_instance.json --expected-size 1 --query-ms 1500 --output data/coordinate_certificate.json
	$(PYTHON) scripts/relation_oracle.py verify data/coordinate_certificate.json

known-log-benchmark: data/known_log_benchmark.csv data/known_log_benchmark_table.tex data/known_log_certificate.json data/known_log_instance.json
	$(PYTHON) scripts/known_log_oracle.py verify data/known_log_certificate.json

known-log-coordinate-benchmark:
	$(PYTHON) scripts/benchmark_known_logs.py --trials 5 --with-smt
	$(PYTHON) scripts/known_log_oracle.py verify data/known_log_certificate.json

s3-benchmark:
	$(PYTHON) scripts/benchmark_s3_oracle.py --query-ms 1500 --width-sweep
	$(PYTHON) scripts/relation_oracle.py verify data/s3_certificate.json

# Optional native-field experiment: cvc5 with CoCoA, selected by CVC5_BIN.
# Uses the frozen S3 targets; the default PDF build only reads its saved table.
finite-field-benchmark:
	$(PYTHON) scripts/benchmark_finite_field.py --query-ms 1500
	$(PYTHON) scripts/relation_oracle.py verify data/finite_field_certificate.json

# Optional F4 experiment: msolve selected by MSOLVE_BIN plus python-flint.
# No optional solver runs during the default PDF build.
elimination-benchmark:
	$(PYTHON) scripts/benchmark_elimination.py --query-ms 2000
	$(PYTHON) scripts/relation_oracle.py verify data/elimination_certificate.json

split-elimination-benchmark:
	$(PYTHON) scripts/benchmark_split_elimination.py --query-ms 2000 --setup-ms 2000
	$(PYTHON) scripts/relation_oracle.py verify data/split_elimination_certificate.json

compact-f4-benchmark:
	$(PYTHON) scripts/benchmark_compact_f4.py --query-ms 2000 --memory-mb 2048

signed-power-benchmark:
	$(PYTHON) scripts/benchmark_signed_powers.py --query-ms 2000
	$(PYTHON) scripts/relation_oracle.py verify data/signed_power_certificate.json

signed-window-benchmark:
	$(PYTHON) scripts/benchmark_signed_windows.py --query-ms 2000
	$(PYTHON) scripts/relation_oracle.py verify data/signed_window_certificate.json

signed-branch-benchmark:
	$(PYTHON) scripts/benchmark_signed_branches.py --search-ms 2000 --query-ms 250
	$(PYTHON) scripts/relation_oracle.py verify data/signed_branch_certificate.json

root-propagation-benchmark:
	$(PYTHON) scripts/benchmark_root_propagation.py --search-ms 2000 --query-ms 250
	$(PYTHON) scripts/relation_oracle.py verify data/root_propagation_certificate.json

norm-search-benchmark:
	$(PYTHON) scripts/benchmark_norm_search.py --search-ms 2000 --query-ms 250
	$(PYTHON) scripts/relation_oracle.py verify data/norm_search_certificate.json

# Optional Boolean compilation: z3-solver plus the d4 compiler selected by D4_BIN.
# Pinned sources and build commands are recorded in data/d4_solver.json.
counted-power-benchmark:
	$(PYTHON) scripts/benchmark_counted_powers.py --query-ms 2000 --memory-mb 2048
	$(PYTHON) scripts/relation_oracle.py verify data/counted_power_certificate.json

# The paired benchmark also needs d4; SAT recovery itself needs only requirements-sat.txt.
incremental-sat-benchmark:
	$(PYTHON) scripts/benchmark_incremental_sat.py --query-ms 2000
	$(PYTHON) scripts/relation_oracle.py verify data/incremental_sat_certificate.json

sat-coverage-audit:
	$(PYTHON) scripts/audit_sat_coverage.py
	$(PYTHON) scripts/relation_oracle.py verify data/randomized_sat_certificate.json

algebraic-encoding-audit:
	$(PYTHON) scripts/audit_algebraic_encodings.py --query-ms 2000 --memory-mb 2048

decision-power-benchmark:
	$(PYTHON) scripts/benchmark_decision_powers.py --search-ms 2000 --memory-mb 2048
	$(PYTHON) scripts/relation_oracle.py verify data/decision_power_certificate.json

eds-public-audit:
	$(PYTHON) scripts/eds_public_audit.py

eds-bias-audit:
	$(PYTHON) scripts/audit_eds_bias.py
	$(PYTHON) scripts/relation_oracle.py verify data/eds_parity_certificate.json

eds-coordinate-character-audit:
	$(PYTHON) scripts/audit_eds_coordinate_character.py
	$(PYTHON) scripts/relation_oracle.py verify data/eds_coordinate_character_certificate.json

eds-gauge-audit:
	$(PYTHON) scripts/eds_gauge_audit.py

interval-product-audit:
	$(PYTHON) scripts/audit_interval_product.py

interval-norm-benchmark:
	$(PYTHON) scripts/benchmark_interval_norm.py
	$(PYTHON) scripts/relation_oracle.py verify data/interval_norm_certificate.json

kernel-jet-audit:
	$(PYTHON) scripts/kernel_jet_audit.py

torsion-lift-audit:
	$(PYTHON) scripts/torsion_lift_audit.py

miller-jet-audit:
	$(PYTHON) scripts/miller_jet_audit.py

lang-fiber-audit:
	$(PYTHON) scripts/audit_lang_fiber.py
	$(PYTHON) scripts/relation_oracle.py verify data/lang_fiber_certificate.json

miller-correlation-audit:
	$(PYTHON) scripts/audit_miller_correlation.py

frobenius-label-audit:
	$(PYTHON) scripts/frobenius_label_audit.py
	$(PYTHON) scripts/relation_oracle.py verify data/frobenius_label_certificate.json

trace-weight-degree-audit:
	$(PYTHON) scripts/trace_weight_degree.py

trace-weight-circuit-audit:
	$(PYTHON) scripts/trace_weight_circuit_audit.py

compact-interval-trace-audit:
	$(PYTHON) scripts/audit_compact_interval_trace.py

compact-dual-residue-audit:
	$(PYTHON) scripts/audit_compact_dual_residue.py
	$(PYTHON) scripts/relation_oracle.py verify data/compact_dual_residue_certificate.json

residue-contraction-audit:
	$(PYTHON) scripts/residue_contraction_audit.py

deformation-primitive-audit:
	$(PYTHON) scripts/deformation_primitive_audit.py

alternating-section-audit:
	$(PYTHON) scripts/audit_alternating_section.py
	$(PYTHON) scripts/relation_oracle.py verify data/alternating_section_certificate.json

miller-character-bound:
	$(PYTHON) scripts/miller_character_bound.py

fourier-phase-audit:
	$(PYTHON) scripts/audit_fourier_phase.py
	$(PYTHON) scripts/relation_oracle.py verify data/fourier_phase_certificate.json

fourier-signal-audit:
	$(PYTHON) scripts/fourier_signal_audit.py
	$(PYTHON) scripts/relation_oracle.py verify data/miller_fourier_certificate.json

division-spectrum-audit:
	$(PYTHON) scripts/division_spectrum_audit.py
	$(PYTHON) scripts/relation_oracle.py verify data/division_spectrum_certificate.json

normalizer-residue-audit:
	$(PYTHON) scripts/audit_normalizer_residue.py
	$(PYTHON) scripts/relation_oracle.py verify data/normalizer_residue_certificate.json

shifted-normalizer-audit:
	$(PYTHON) scripts/shifted_normalizer_audit.py
	$(PYTHON) scripts/relation_oracle.py verify data/shifted_normalizer_certificate.json

kernel-norm-jet-benchmark:
	$(PYTHON) scripts/benchmark_kernel_norm_jet.py
	$(PYTHON) scripts/relation_oracle.py verify data/kernel_norm_jet_certificate.json

s3-search-audit:
	$(PYTHON) scripts/audit_s3_search.py

collision-benchmark: data/collision_benchmark.csv data/collision_benchmark.json data/collision_benchmark_table.tex data/collision_certificate.json data/collision_instance.json
	$(PYTHON) scripts/relation_oracle.py verify data/collision_certificate.json

clean:
	rm -rf $(BUILD)

distclean: clean
	rm -f $(PAPER) figures/*.pdf data/R_session_info.txt
