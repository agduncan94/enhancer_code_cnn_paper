# ####################################################################################################################
# create_motif_importance_by_interaction_plot.R
#
# Plot motif importance vs the absolute interactions for the interpretable model
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================
library(tidyverse)
library(cowplot)

# ====================================================================================================================
# Main code
# ====================================================================================================================

# Load motif importance data
motif_weights_df <- read_tsv("interpretable_output/motif_wt_dntr.tsv")
motif_weights_df <- motif_weights_df %>% select(Name, Id, `Motif 2iL Weight`)

# Load motif interaction data
motif_int_df <- read_tsv("interpretable_output/motif_interactions_dntr.tsv")
#motif_int_df <- read_tsv("interpretable_output/motif_interactions_transposed.tsv")


# Get summarized interactions
motif_int_df <- motif_int_df %>% mutate(abs_interaction_weight = rowSums(abs(across(where(is.numeric))), na.rm=TRUE))
#motif_int_df <- motif_int_df %>% mutate(abs_interaction_weight = rowSums(across(where(is.numeric)), na.rm=TRUE))
motif_int_df <- motif_int_df %>% separate(Name, c("Name", "Id"), sep="_")

motif_int_filter_df <- motif_int_df %>% select(Name, Id, abs_interaction_weight)

# Create combined df
# Join by IDs (RORA has a duplicate)
combined_motif_df <- inner_join(motif_weights_df, motif_int_filter_df, by="Id")

# Create scatterplot
#combined_motif_df %>% ggplot(aes(x = `Motif 2iL Weight`, y = abs_interaction_weight)) +
#  geom_point()

norm_combined_motif_df <- combined_motif_df %>% select(`Motif 2iL Weight`, abs_interaction_weight)
norm_combined_motif_df <- scale(norm_combined_motif_df)
norm_combined_motif_df <- as.data.frame(norm_combined_motif_df)
norm_combined_motif_df$Name.x <- combined_motif_df$Name.x
norm_combined_motif_df %>% ggplot(aes(x = `Motif 2iL Weight`, y = abs_interaction_weight, label=Name.x)) +
  geom_point()+geom_text(hjust=0, vjust=0) + theme_bw() + xlab('Motif weight') + ylab('Sum of absolute motif interaction weight')

