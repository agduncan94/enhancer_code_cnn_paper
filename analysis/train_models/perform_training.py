# ####################################################################################################################
# perform_training.py
#
# Train model using the STARR-seq data
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================
import sys
import models

# ====================================================================================================================
# Arguments
# ====================================================================================================================
model_type = sys.argv[1]
replicate = sys.argv[2]

# ====================================================================================================================
# Main code
# ====================================================================================================================
if model_type == "deepstarr":
    models.train_deepstarr(replicate, model_type)
elif model_type == "explainn":
    models.train_explainn(replicate, model_type)
elif model_type == "motif_db_deepstarr":
    models.train_motif_db_deepstarr(replicate, model_type)
elif model_type == "motif_learned_deepstarr":
    models.train_motif_learned_deepstarr(replicate, model_type)
elif model_type == "motif_db_linear_model":
    models.train_motif_db_linear_model(replicate, model_type)
elif model_type == "motif_learned_linear_model":
    models.train_motif_learned_linear_model(replicate, model_type)
elif model_type == "motif_learned_deepstarr_linear_model":
    models.train_deepstarr_linear_model(replicate, model_type)
