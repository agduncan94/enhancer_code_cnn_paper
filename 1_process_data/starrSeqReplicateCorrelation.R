library("tidyverse")
library("DESeq2")

# https://hbctraining.github.io/DGE_workshop/lessons/02_DGE_count_normalization.html
# The above link shows how to get normalized counts

# Load read counts (Note this example is only 2iL peaks)
read.counts <- read_tsv("processing/read_counts/deepSTARR.input.sequences.mesc.counts.tsv")
colnames(read.counts) <- str_remove_all(colnames(read.counts), "'")
colnames(read.counts) <- str_remove(colnames(read.counts), "#")

# Remove NAs
read.counts <- read.counts[complete.cases(read.counts), ]

# Add pseudocount
read.counts[read.counts==0] <- 1
read.counts.no.loc <- read.counts %>% select(-(1:3))

# Split by type and replicate
read.counts.2il.rep1 <- read.counts.no.loc %>% select(1,3)
read.counts.2il.rep2 <- read.counts.no.loc %>% select(2,4)
read.counts.sl.rep1 <- read.counts.no.loc %>% select(5,7)
read.counts.sl.rep2 <- read.counts.no.loc %>% select(6,8)

# File to store results
activity_file <- read.counts %>% select(1:3)

# Perform DESeq2 on 2iL rep1
annotations.2il.rep1 <- data.frame(type=factor(c("Input_1", "Experiment_1"),levels=c("Input_1", "Experiment_1")),
                              row.names = c("2il_input_rep1", "2il_output_rep1"))

dds_2il.rep1 <- DESeqDataSetFromMatrix(countData = as.matrix(read.counts.2il.rep1),
                                  colData = annotations.2il.rep1,
                                  design= ~ type)
dds_2il.rep1 <- estimateSizeFactors(dds_2il.rep1)
normalized_counts_rep1 <- counts(dds_2il.rep1, normalized=TRUE)
normalized_counts_rep1 <- as_tibble(normalized_counts_rep1)
activity_file['norm_2il_input_rep1'] <- normalized_counts_rep1['2il_input_rep1']
activity_file['norm_2il_output_rep1'] <- normalized_counts_rep1['2il_output_rep1']
activity_file <- activity_file %>% mutate(norm_2il_rep1_log2_fc = log2(`norm_2il_output_rep1` / `norm_2il_input_rep1`))

# Perform DESeq2 on 2iL rep2
annotations.2il.rep2 <- data.frame(type=factor(c("Input_2", "Experiment_2"),levels=c("Input_2", "Experiment_2")),
                                   row.names = c("2il_input_rep2", "2il_output_rep2"))

dds_2il.rep2 <- DESeqDataSetFromMatrix(countData = as.matrix(read.counts.2il.rep2),
                                       colData = annotations.2il.rep2,
                                       design= ~ type)
dds_2il.rep2 <- estimateSizeFactors(dds_2il.rep2)
normalized_counts_rep2 <- counts(dds_2il.rep2, normalized=TRUE)
normalized_counts_rep2 <- as_tibble(normalized_counts_rep2)
activity_file['norm_2il_input_rep2'] <- normalized_counts_rep2['2il_input_rep2']
activity_file['norm_2il_output_rep2'] <- normalized_counts_rep2['2il_output_rep2']
activity_file <- activity_file %>% mutate(norm_2il_rep2_log2_fc = log2(`norm_2il_output_rep2` / `norm_2il_input_rep2`))

# Perform DESeq2 on sl rep1
annotations.sl.rep1 <- data.frame(type=factor(c("Input_1", "Experiment_1"),levels=c("Input_1", "Experiment_1")),
                                  row.names = c("sl_input_rep1", "sl_output_rep1"))

dds_sl.rep1 <- DESeqDataSetFromMatrix(countData = as.matrix(read.counts.sl.rep1),
                                      colData = annotations.sl.rep1,
                                      design= ~ type)
dds_sl.rep1 <- estimateSizeFactors(dds_sl.rep1)
normalized_counts_rep1 <- counts(dds_sl.rep1, normalized=TRUE)
normalized_counts_rep1 <- as_tibble(normalized_counts_rep1)
activity_file['norm_sl_input_rep1'] <- normalized_counts_rep1['sl_input_rep1']
activity_file['norm_sl_output_rep1'] <- normalized_counts_rep1['sl_output_rep1']
activity_file <- activity_file %>% mutate(norm_sl_rep1_log2_fc = log2(`norm_sl_output_rep1` / `norm_sl_input_rep1`))

# Perform DESeq2 on sl rep2
annotations.sl.rep2 <- data.frame(type=factor(c("Input_2", "Experiment_2"),levels=c("Input_2", "Experiment_2")),
                                  row.names = c("sl_input_rep2", "sl_output_rep2"))

dds_sl.rep2 <- DESeqDataSetFromMatrix(countData = as.matrix(read.counts.sl.rep2),
                                      colData = annotations.sl.rep2,
                                      design= ~ type)
dds_sl.rep2 <- estimateSizeFactors(dds_sl.rep2)
normalized_counts_rep2 <- counts(dds_sl.rep2, normalized=TRUE)
normalized_counts_rep2 <- as_tibble(normalized_counts_rep2)
activity_file['norm_sl_input_rep2'] <- normalized_counts_rep2['sl_input_rep2']
activity_file['norm_sl_output_rep2'] <- normalized_counts_rep2['sl_output_rep2']
activity_file <- activity_file %>% mutate(norm_sl_rep2_log2_fc = log2(`norm_sl_output_rep2` / `norm_sl_input_rep2`))

activity_file_lfc <- activity_file %>% select(1:3, 6,9,12,15)

# Get correlation
cor(activity_file_lfc$norm_2il_rep1_log2_fc, activity_file_lfc$norm_2il_rep2_log2_fc, method="pearson")
cor(activity_file_lfc$norm_sl_rep1_log2_fc, activity_file_lfc$norm_sl_rep2_log2_fc, method="pearson")


