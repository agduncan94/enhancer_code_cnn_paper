#/bin/bash

# SOX2, SOX2, OCT4, OCT4, ESRRB, KLF4, KLF4
# Cohen then JASPAR consensus
#declare -a seqs=('CTCATTGTTT' 'AAACAATGGAA' 'GGATGCTAAT' 'TATGCAAAT' 'TTCAAGGTCA' 'GGGCGGGGCC' 'TGGGTGGGGC')

# SOX2 SRR111 motifs
# NFIL3, SP1_1, SP1_2, TFAP2C_1, TFAP2C_2, GBX2, ZNF263_1, ZNF263_2, STAT1, SOX3, POU5F1::SOX2, ESRRB
# Original in sequences then mutant
declare -a seqs=('tttcgtagcta' 'tttcggcgcta' 'ctcagccccc' 'ataagccccc' 'GCTCCACCCCT' 'GATACACCCCT' 'TACCTTGGGGCT' 'TACATTGGTGCT' 'CCCCTGGAGCT' 'CCACTGGATCT' 'GACAATTAGG' 'GACACGTAGG' 'GAAGGTGGAGGACAATTAGGG' 'GTACGTGGAGGACAATTAGGG' 'GAGGAAGGAGCTGGAGGAGAG' 'GAGCAGGGAGCTGGAGGAGAG' 'AAAAAAAGAACCTG' 'AAAAAAATCACCTG' 'AAACAAAGGGG' 'AACCACAGGGG' 'CATTGAAAttgagag' 'CACTGAAGttgagag' 'GCTTCAAGGTGA' 'GCTTCATGATGA')
for seq in "${seqs[@]}"
do
    echo $seq
	python seq_effect_size_in_data.py ../../process_data/output/Sequences_Train.txt ${seq} 0
	#python seq_effect_size_in_data.py ../../process_data/output/Sequences_Train.txt ${seq} 1
	echo '=============================================================================================='
done
