# ============================================================
#   SUBSPACE CLUSTERING ON MEDICAL DATA
#   Topic: Patient clustering using subspace projections
# ============================================================

library(ggplot2)
library(dplyr)
library(tidyr)
library(factoextra)
library(cluster)
library(Rtsne)
library(ggpubr)
library(viridis)
library(reshape2)

set.seed(42)

# ── CREATE PLOTS FOLDER ──────────────────────────────────────
dir.create("plots", showWarnings = FALSE)


# ════════════════════════════════════════════════════════════
# 1.  SIMULATE MEDICAL DATASET
#     300 patients × 10 biomarkers
#     3 hidden disease groups embedded in different subspaces
# ════════════════════════════════════════════════════════════

n <- 300

# Group A — Cardiovascular patients
groupA <- data.frame(
  patient_id  = paste0("P", 1:100),
  group_true  = "Cardiovascular",
  cholesterol = rnorm(100, 220, 20),
  blood_pressure = rnorm(100, 140, 15),
  heart_rate  = rnorm(100, 85,  10),
  glucose     = rnorm(100, 95,  12),
  bmi         = rnorm(100, 28,   4),
  creatinine  = rnorm(100, 1.0,  0.2),
  hemoglobin  = rnorm(100, 14,   1.5),
  wbc         = rnorm(100, 7500, 1000),
  platelets   = rnorm(100, 250000, 40000),
  crp         = rnorm(100, 8,    3)
)

# Group B — Diabetic patients
groupB <- data.frame(
  patient_id  = paste0("P", 101:200),
  group_true  = "Diabetic",
  cholesterol = rnorm(100, 190, 20),
  blood_pressure = rnorm(100, 120, 10),
  heart_rate  = rnorm(100, 78,   8),
  glucose     = rnorm(100, 180,  30),
  bmi         = rnorm(100, 33,   5),
  creatinine  = rnorm(100, 1.3,  0.3),
  hemoglobin  = rnorm(100, 12,   1.5),
  wbc         = rnorm(100, 8000, 1200),
  platelets   = rnorm(100, 230000, 35000),
  crp         = rnorm(100, 5,    2)
)

# Group C — Healthy controls
groupC <- data.frame(
  patient_id  = paste0("P", 201:300),
  group_true  = "Healthy",
  cholesterol = rnorm(100, 170, 15),
  blood_pressure = rnorm(100, 110,  8),
  heart_rate  = rnorm(100, 70,   7),
  glucose     = rnorm(100, 85,   8),
  bmi         = rnorm(100, 23,   3),
  creatinine  = rnorm(100, 0.9,  0.1),
  hemoglobin  = rnorm(100, 15,   1),
  wbc         = rnorm(100, 6500, 800),
  platelets   = rnorm(100, 270000, 30000),
  crp         = rnorm(100, 2,    1)
)

medical_data <- bind_rows(groupA, groupB, groupC)
biomarkers   <- c("cholesterol","blood_pressure","heart_rate","glucose",
                  "bmi","creatinine","hemoglobin","wbc","platelets","crp")

# Scale biomarkers
scaled_data <- scale(medical_data[, biomarkers])


# ════════════════════════════════════════════════════════════
# 2.  SUBSPACE SELECTION VIA PCA
#     Find which subspace (combo of features) best separates
# ════════════════════════════════════════════════════════════

pca_result <- prcomp(scaled_data, center = FALSE, scale. = FALSE)
pca_df     <- as.data.frame(pca_result$x)
pca_df$group_true <- medical_data$group_true

# Variance explained
var_explained <- summary(pca_result)$importance[2, ] * 100

cat("\n📊 Variance explained by each PC:\n")
print(round(var_explained[1:5], 2))


# ════════════════════════════════════════════════════════════
# 3.  SUBSPACE CLUSTERING  (k-means in PCA subspace)
# ════════════════════════════════════════════════════════════

# Use top 4 PCs as the meaningful subspace
subspace_dims <- pca_result$x[, 1:4]
km_result     <- kmeans(subspace_dims, centers = 3, nstart = 50)

medical_data$cluster <- factor(km_result$cluster)

# Map cluster labels to closest true group
pca_df$cluster <- factor(km_result$cluster)


# ════════════════════════════════════════════════════════════
# 4.  PLOT 1 — Elbow Curve (optimal k)
# ════════════════════════════════════════════════════════════

wss <- sapply(1:8, function(k) {
  kmeans(subspace_dims, centers = k, nstart = 30)$tot.withinss
})

elbow_df <- data.frame(k = 1:8, wss = wss)

p1 <- ggplot(elbow_df, aes(x = k, y = wss)) +
  geom_line(color = "#2C7BB6", linewidth = 1.2) +
  geom_point(size = 4, color = "#D7191C") +
  geom_vline(xintercept = 3, linetype = "dashed", color = "gray50") +
  annotate("text", x = 3.3, y = max(wss)*0.9,
           label = "Optimal k=3", color = "gray40", size = 4) +
  labs(title = "Elbow Method — Subspace Clustering",
       subtitle = "Within-cluster sum of squares vs number of clusters",
       x = "Number of Clusters (k)", y = "Total WSS") +
  theme_minimal(base_size = 13) +
  theme(plot.title = element_text(face = "bold"))

ggsave("plots/01_elbow_curve.png", p1, width = 7, height = 5, dpi = 150)
cat("✅ Saved: plots/01_elbow_curve.png\n")


# ════════════════════════════════════════════════════════════
# 5.  PLOT 2 — PCA Subspace: PC1 vs PC2
# ════════════════════════════════════════════════════════════

p2 <- ggplot(pca_df, aes(x = PC1, y = PC2, color = cluster, shape = group_true)) +
  geom_point(alpha = 0.8, size = 2.5) +
  scale_color_viridis_d(option = "plasma", name = "Cluster") +
  scale_shape_manual(values = c(16, 17, 15), name = "True Group") +
  labs(title    = "Subspace Clustering — PC1 vs PC2",
       subtitle = sprintf("PC1: %.1f%%  |  PC2: %.1f%% variance explained",
                          var_explained[1], var_explained[2]),
       x = paste0("PC1 (", round(var_explained[1],1), "%)"),
       y = paste0("PC2 (", round(var_explained[2],1), "%)")) +
  theme_minimal(base_size = 13) +
  theme(plot.title = element_text(face = "bold"))

ggsave("plots/02_pca_subspace.png", p2, width = 8, height = 6, dpi = 150)
cat("✅ Saved: plots/02_pca_subspace.png\n")


# ════════════════════════════════════════════════════════════
# 6.  PLOT 3 — t-SNE visualization (non-linear subspace)
# ════════════════════════════════════════════════════════════

tsne_result <- Rtsne(scaled_data, dims = 2, perplexity = 30,
                     verbose = FALSE, max_iter = 1000)
tsne_df <- data.frame(
  tSNE1      = tsne_result$Y[,1],
  tSNE2      = tsne_result$Y[,2],
  cluster    = factor(km_result$cluster),
  group_true = medical_data$group_true
)

p3 <- ggplot(tsne_df, aes(x = tSNE1, y = tSNE2, color = cluster, shape = group_true)) +
  geom_point(alpha = 0.8, size = 2.5) +
  scale_color_viridis_d(option = "magma", name = "Cluster") +
  scale_shape_manual(values = c(16, 17, 15), name = "True Group") +
  labs(title    = "t-SNE Subspace Visualization",
       subtitle = "Non-linear projection revealing cluster structure",
       x = "t-SNE Dimension 1", y = "t-SNE Dimension 2") +
  theme_minimal(base_size = 13) +
  theme(plot.title = element_text(face = "bold"))

ggsave("plots/03_tsne.png", p3, width = 8, height = 6, dpi = 150)
cat("✅ Saved: plots/03_tsne.png\n")


# ════════════════════════════════════════════════════════════
# 7.  PLOT 4 — Feature Loading Heatmap
#     Which biomarkers define each subspace dimension?
# ════════════════════════════════════════════════════════════

loadings <- as.data.frame(pca_result$rotation[, 1:4])
loadings$biomarker <- rownames(loadings)
loadings_long <- melt(loadings, id.vars = "biomarker",
                      variable.name = "PC", value.name = "loading")

p4 <- ggplot(loadings_long, aes(x = PC, y = biomarker, fill = loading)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = round(loading, 2)), size = 3.2) +
  scale_fill_gradient2(low = "#2C7BB6", mid = "white", high = "#D7191C",
                       midpoint = 0, name = "Loading") +
  labs(title    = "PCA Subspace — Biomarker Loadings",
       subtitle = "How each biomarker contributes to each subspace dimension",
       x = "Principal Component", y = "Biomarker") +
  theme_minimal(base_size = 13) +
  theme(plot.title = element_text(face = "bold"))

ggsave("plots/04_loadings_heatmap.png", p4, width = 7, height = 6, dpi = 150)
cat("✅ Saved: plots/04_loadings_heatmap.png\n")


# ════════════════════════════════════════════════════════════
# 8.  PLOT 5 — Biomarker Profiles per Cluster (Radar-style bar)
# ════════════════════════════════════════════════════════════

cluster_profiles <- medical_data %>%
  group_by(cluster) %>%
  summarise(across(all_of(biomarkers), ~ scale(.)[,1] %>% mean()), .groups = "drop")

profile_long <- melt(as.data.frame(cluster_profiles),
                     id.vars = "cluster",
                     variable.name = "biomarker",
                     value.name = "z_score")

p5 <- ggplot(profile_long, aes(x = biomarker, y = z_score, fill = cluster)) +
  geom_col(position = "dodge", alpha = 0.85) +
  scale_fill_viridis_d(option = "cividis", name = "Cluster") +
  geom_hline(yintercept = 0, linetype = "dashed", color = "gray50") +
  labs(title    = "Cluster Biomarker Profiles",
       subtitle = "Mean z-score per biomarker across subspace clusters",
       x = "Biomarker", y = "Mean Z-Score") +
  theme_minimal(base_size = 13) +
  theme(plot.title    = element_text(face = "bold"),
        axis.text.x   = element_text(angle = 35, hjust = 1))

ggsave("plots/05_cluster_profiles.png", p5, width = 9, height = 6, dpi = 150)
cat("✅ Saved: plots/05_cluster_profiles.png\n")


# ════════════════════════════════════════════════════════════
# 9.  SILHOUETTE SCORE — Cluster quality in subspace
# ════════════════════════════════════════════════════════════

sil <- silhouette(km_result$cluster, dist(subspace_dims))
cat(sprintf("\n🏆 Average Silhouette Score: %.3f\n", mean(sil[,3])))
cat("   (closer to 1.0 = well-separated clusters in subspace)\n\n")


# ════════════════════════════════════════════════════════════
# 10. SUMMARY TABLE
# ════════════════════════════════════════════════════════════

summary_tbl <- medical_data %>%
  count(cluster, group_true) %>%
  arrange(cluster, group_true)

cat("📋 Cluster vs True Group mapping:\n")
print(summary_tbl)

cat("\n✅ All done! Check your plots/ folder for 5 visualizations.\n")