#/bin/bash

# SOX2, SOX2, OCT4, OCT4, ESRRB, KLF4, KLF4
# Cohen then JASPAR consensus
declare -a seqs=('CTCATTGTTT' 'AAACAATGGAA' 'GGATGCTAAT' 'TATGCAAAT' 'TTCAAGGTCA' 'GGGCGGGGCC' 'TGGGTGGGGC')
for seq in "${seqs[@]}"
do
	python identify_sequence_matches_in_fasta.py ../process_data/output/Sequences_Train.fa ${seq}
done
