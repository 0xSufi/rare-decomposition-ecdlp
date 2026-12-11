suppressPackageStartupMessages({
  library(ggplot2)
  library(scales)
})

dir.create("figures", showWarnings = FALSE, recursive = TRUE)

navy <- "#15324B"
blue <- "#167D9A"
teal <- "#27A897"
gold <- "#D69A2D"
red <- "#B94A48"
grey <- "#59636E"
palette <- c(navy, blue, teal, gold, red)

theme_paper <- theme_minimal(base_size = 10, base_family = "serif") +
  theme(
    plot.title = element_text(face = "bold", colour = navy, size = 12),
    plot.subtitle = element_text(colour = grey, size = 9),
    plot.caption = element_text(colour = grey, hjust = 0, size = 8),
    panel.grid.minor = element_blank(),
    panel.grid.major = element_line(colour = "#E4E9ED", linewidth = 0.3),
    axis.title = element_text(colour = navy),
    legend.title = element_text(face = "bold", colour = navy),
    legend.position = "bottom",
    strip.text = element_text(face = "bold", colour = navy),
    plot.margin = margin(8, 10, 8, 8)
  )

m <- seq(3, 16, length.out = 500)
d_values <- c(0, 0.02, 0.05, 0.10)
complexity <- do.call(rbind, lapply(d_values, function(d) {
  data.frame(
    m = m,
    exponent = ifelse(d <= 1 / m, 2 * (1 + d) / (m + 1), d + 1 / m),
    oracle = paste0("d = ", sprintf("%.2f", d))
  )
}))
standard <- data.frame(m = m, exponent = 2 / m)
standard <- standard[standard$exponent <= 0.61, ]

figure1 <- ggplot(complexity, aes(m, exponent, colour = oracle)) +
  geom_hline(yintercept = 0.5, linetype = "dotted", colour = grey, linewidth = 0.7) +
  geom_line(data = standard, aes(m, exponent, linetype = "Standard balance"),
            colour = grey, linewidth = 0.75, inherit.aes = FALSE) +
  geom_line(linewidth = 0.9) +
  geom_vline(xintercept = 4, colour = "#BCC7CF", linewidth = 0.4) +
  scale_colour_manual(values = palette) +
  scale_linetype_manual(values = c("Standard balance" = "dashed"), name = NULL) +
  scale_x_continuous(breaks = seq(4, 16, 2)) +
  scale_y_continuous(breaks = seq(0.1, 0.6, 0.1), limits = c(0.1, 0.61)) +
  labs(
    title = "Rare-decomposition rebalancing",
    subtitle = expression("Total-work exponent in " * r^{E + o(1)} * "; lower is better"),
    x = "Number of summands, m",
    y = "Exponent E",
    colour = "Oracle cost",
    caption = "The dotted line is the generic square-root exponent. Solid curves use the balanced rare regime when d < 1/m."
  ) +
  theme_paper

ggsave("figures/complexity_map.pdf", figure1, width = 7.1, height = 4.0, device = cairo_pdf)

balance <- do.call(rbind, lapply(c(4, 7, 11), function(mm) {
  beta <- seq(0.005, 0.45, length.out = 600)
  data.frame(
    m = paste0("m = ", mm),
    beta = beta,
    relation = 1 - (mm - 1) * beta,
    linear_algebra = 2 * beta,
    optimum = 1 / (mm + 1)
  )
}))
balance_long <- rbind(
  data.frame(m = balance$m, beta = balance$beta, exponent = balance$relation,
             stage = "Relation generation"),
  data.frame(m = balance$m, beta = balance$beta, exponent = balance$linear_algebra,
             stage = "Sparse linear algebra")
)
balance_long <- balance_long[balance_long$exponent >= 0 & balance_long$exponent <= 1.05, ]
balance$m <- factor(balance$m, levels = c("m = 4", "m = 7", "m = 11"))
balance_long$m <- factor(balance_long$m, levels = c("m = 4", "m = 7", "m = 11"))
optima <- unique(balance[, c("m", "optimum")])

figure2 <- ggplot(balance_long, aes(beta, exponent, colour = stage)) +
  geom_line(linewidth = 0.85) +
  geom_vline(data = optima, aes(xintercept = optimum),
             linetype = "dotted", colour = grey, linewidth = 0.45) +
  facet_wrap(~m, scales = "free_x", nrow = 1) +
  scale_colour_manual(values = c(blue, gold)) +
  scale_y_continuous(limits = c(0, 1.05), breaks = seq(0, 1, 0.25)) +
  scale_x_continuous(labels = label_number(accuracy = 0.01)) +
  labs(
    title = "Work balance in the idealized sub-polynomial-oracle model",
    subtitle = "Exponents of relation generation and sparse linear algebra as functions of factor-base exponent beta",
    x = expression("Factor-base exponent " * beta * ", where " * B == r^beta),
    y = "Work exponent",
    colour = NULL,
    caption = "Dotted vertical lines mark beta = 1/(m+1). Actual fixed-size oracle costs must be added before drawing cryptographic conclusions."
  ) +
  theme_paper +
  theme(axis.text.x = element_text(size = 8))

ggsave("figures/work_balance.pdf", figure2, width = 7.1, height = 3.45, device = cairo_pdf)

results <- read.csv("data/toy_results.csv")
mu <- 81 / 541
summary_label <- sprintf(
  "%d/%d verified recoveries | median attempts = %.1f | aggregate decomposition rate = %.4f | theoretical mu = %.4f",
  sum(results$verified), nrow(results), median(results$attempts),
  sum(results$decompositions) / sum(results$attempts), mu
)

figure3 <- ggplot(results, aes(attempts, decompositions)) +
  geom_abline(intercept = 0, slope = mu, linetype = "dashed", colour = grey, linewidth = 0.7) +
  geom_point(aes(size = rows), colour = blue, alpha = 0.72) +
  geom_smooth(method = "lm", formula = y ~ x, se = FALSE, colour = gold, linewidth = 0.8) +
  scale_size_continuous(range = c(2.2, 4.2), breaks = pretty(results$rows)) +
  scale_x_continuous(breaks = pretty_breaks(6)) +
  scale_y_continuous(breaks = pretty_breaks(6)) +
  labs(
    title = "End-to-end toy-curve validation",
    subtitle = summary_label,
    x = "Random-target attempts per recovery",
    y = "Successful decompositions",
    size = "Relation rows",
    caption = paste(strwrap(paste0(
      "Curve over F_509 with prime group order 541; m = 4 and three points per factor base. ",
      "Dashed line: expected rate mu = 81/541. Solid line: fitted trend."
    ), width = 105), collapse = "\n")
  ) +
  theme_paper

ggsave("figures/toy_validation.pdf", figure3, width = 7.1, height = 4.0, device = cairo_pdf)

writeLines(capture.output(sessionInfo()), "data/R_session_info.txt")
cat("Generated figures/complexity_map.pdf, figures/work_balance.pdf, figures/toy_validation.pdf\n")
