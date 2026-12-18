suppressPackageStartupMessages({
  library("tidyverse")
  library("DESeq2")
})

set.seed(42)

# Get arguments
args <- commandArgs(trailingOnly = TRUE)

sequence_length <- args[1]
output_dir <- args[2]
final_output_dir <- args[3]
flanking <- as.integer(args[4])
random <- as.integer(args[5])
open_chromatin <- as.integer(args[6])
deseq_out_dir <- ifelse(length(args) >= 7, args[7], output_dir)

test_chromosome <- "chr2"
validation_chromosome <- "chr4"

# Load read counts file
starr_seq_2il_read_counts <- read_tsv(paste(output_dir, "/starr.seq.mesc.2il.mm10_peaks.raw_counts.tsv", sep=""), show_col_types = FALSE)
starr_seq_sl_read_counts <- read_tsv(paste(output_dir, "/starr.seq.mesc.sl.mm10_peaks.raw_counts.tsv", sep=""), show_col_types = FALSE)
starr_seq_sl_flanks <- read_tsv(paste(output_dir, "/starr.seq.mesc.sl.mm10_peaks.shifted.raw_counts.tsv", sep=""), show_col_types = FALSE)
starr_seq_2il_flanks <- read_tsv(paste(output_dir, "/starr.seq.mesc.2il.mm10_peaks.shifted.raw_counts.tsv", sep=""), show_col_types = FALSE)
random_regions_read_counts <- read_tsv(paste(output_dir, "/starr.seq.mesc.mm10_random_regions.raw_counts.tsv", sep=""), show_col_types = FALSE)
open_chromatin_regions_read_counts <- read_tsv(paste(output_dir, "/starr.seq.mesc.mm10_open_chromatin.raw_counts.tsv", sep=""), show_col_types = FALSE)

read_count_df <- bind_rows(list(starr_seq_2il_read_counts, starr_seq_sl_read_counts, starr_seq_sl_flanks, starr_seq_2il_flanks, random_regions_read_counts, open_chromatin_regions_read_counts))
#read_count_df <- bind_rows(list(starr_seq_2il_read_counts, starr_seq_sl_read_counts, random_regions_read_counts, open_chromatin_regions_read_counts))

# Drop chr_start_end column
read_count_df <- read_count_df %>% select(-chr_start_end)

# Remove NAs
read_count_df <- read_count_df[complete.cases(read_count_df), ]

# Add pseudocount to read count columns only (leave chr, start, end untouched)
count_cols <- 4:ncol(read_count_df)
read_count_df[, count_cols][read_count_df[, count_cols] == 0] <- 1

# Set row names to the name column
read_count_df <- read_count_df %>% column_to_rownames(var = "name")

# Split into multiple data frames for fold change calculations
read.counts.no.loc <- read_count_df %>% select(-(1:3))
read.counts.2il <- read.counts.no.loc %>% select(1,2,5,6)
read.counts.sl <- read.counts.no.loc %>% select(3,4,7,8)

# Perform DESeq2 on 2iL
annotations.2il <- data.frame(type=factor(c(rep("Input",2), rep("Experiment",2)),levels=c("Input", "Experiment")),
                      row.names = names(read.counts.2il))

dds_2il <- suppressMessages(DESeqDataSetFromMatrix(countData = as.matrix(read.counts.2il),
                              colData = annotations.2il,
                              design= ~ type))
dds_2il <- suppressMessages(DESeq(dds_2il, quiet = TRUE))
res_2il <- results(dds_2il)

# Perform DESeq2 on SL
annotations.sl <- data.frame(type=factor(c(rep("Input",2), rep("Experiment",2)),levels=c("Input", "Experiment")),
                              row.names = names(read.counts.sl))
dds_sl <- suppressMessages(DESeqDataSetFromMatrix(countData = as.matrix(read.counts.sl),
                              colData = annotations.sl,
                              design= ~ type))
dds_sl <- suppressMessages(DESeq(dds_sl, quiet = TRUE))
res_sl <- results(dds_sl)

# Create data with transformed counts
activity_file <- read_count_df %>% select(1:3)
activity_file <- activity_file %>% rownames_to_column(var = "name") %>% select(2,3,4,1)
res_2il_df <- res_2il %>% as.data.frame() %>% rownames_to_column(var = "name")
res_sl_df <- res_sl %>% as.data.frame()%>% rownames_to_column(var = "name")

combined_df <- activity_file %>% inner_join(res_2il_df, by = "name")
combined_df <- combined_df %>% inner_join(res_sl_df, by = "name", suffix=c(".2il", ".sl"))

combined_df <- combined_df %>% select(1:4,6,12) %>%
  dplyr::rename(log2foldchange_2il = log2FoldChange.2il,
                log2foldchange_sl = log2FoldChange.sl)

write_tsv(combined_df, paste(deseq_out_dir, "/deseq2_results_full.tsv", sep=""))

# Create training set
activity_file_training <- combined_df %>% filter(chr != test_chromosome & chr != validation_chromosome)

if (flanking == 0) {
  activity_file_training <- activity_file_training %>% filter(!str_detect(name, "shifted"))
}
if (random == 0) {
  activity_file_training <- activity_file_training %>% filter(!str_detect(name, "random"))
}
if (open_chromatin == 0) {
  activity_file_training <- activity_file_training %>% filter(!str_detect(name, "open_chromatin"))
}  

activity_file_training_txt <- activity_file_training %>% select(4,5,6)
write_tsv(activity_file_training_txt, paste(final_output_dir, "/Sequences_Train.txt", sep=""))
activity_file_training_bed <- activity_file_training %>% select(1,2,3,4)
write_tsv(activity_file_training_bed, paste(final_output_dir, "/Sequences_Train.bed", sep=""), col_names=FALSE)

# Create testing set with only peaks
activity_file_testing <- combined_df %>% filter(chr == test_chromosome)
activity_file_testing <- activity_file_testing %>% filter(!str_detect(name, "shifted") & !str_detect(name, "random") & !str_detect(name, "open_chromatin"))
activity_file_testing_txt <- activity_file_testing %>% select(4,5,6)
write_tsv(activity_file_testing_txt, paste(final_output_dir, "/Sequences_Test_peaks_only.txt", sep=""))
activity_file_testing_bed <- activity_file_testing %>% select(1,2,3,4)
write_tsv(activity_file_testing_bed, paste(final_output_dir, "/Sequences_Test_peaks_only.bed", sep=""), col_names=FALSE)
n_test_peaks <- nrow(activity_file_testing)

# Create testing set with augmentations
activity_file_testing <- combined_df %>% filter(chr == test_chromosome)
activity_file_testing_txt <- activity_file_testing %>% select(4,5,6)
write_tsv(activity_file_testing_txt, paste(final_output_dir, "/Sequences_Test.txt", sep=""))
activity_file_testing_bed <- activity_file_testing %>% select(1,2,3,4)
write_tsv(activity_file_testing_bed, paste(final_output_dir, "/Sequences_Test.bed", sep=""), col_names=FALSE)
n_test_all <- nrow(activity_file_testing)

# Create validation set with only peaks
activity_file_validation <- combined_df %>% filter(chr == validation_chromosome)
activity_file_validation <- activity_file_validation %>% filter(!str_detect(name, "shifted") & !str_detect(name, "random") & !str_detect(name, "open_chromatin"))
activity_file_validation_txt <- activity_file_validation %>% select(4,5,6)
write_tsv(activity_file_validation_txt, paste(final_output_dir, "/Sequences_Validation_peaks_only.txt", sep=""))
activity_file_validation_bed <- activity_file_validation %>% select(1,2,3,4)
write_tsv(activity_file_validation_bed, paste(final_output_dir, "/Sequences_Validation_peaks_only.bed", sep=""), col_names=FALSE)
n_val_peaks <- nrow(activity_file_validation)

# Create validation set with augmentations
activity_file_validation <- combined_df %>% filter(chr == validation_chromosome)
activity_file_validation_txt <- activity_file_validation %>% select(4,5,6)
write_tsv(activity_file_validation_txt, paste(final_output_dir, "/Sequences_Validation.txt", sep=""))
activity_file_validation_bed <- activity_file_validation %>% select(1,2,3,4)
write_tsv(activity_file_validation_bed, paste(final_output_dir, "/Sequences_Validation.bed", sep=""), col_names=FALSE)
n_val_all <- nrow(activity_file_validation)

cat(sprintf(
  "[5_getActivityDataForInputSequences] Splits written -> Train: %d | Val: %d (peaks only: %d) | Test: %d (peaks only: %d)\n",
  nrow(activity_file_training), n_val_all, n_val_peaks, n_test_all, n_test_peaks
))
