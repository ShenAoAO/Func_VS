data_path=""

save_root=""
save_name=""
save_dir="${save_root}/savedir_screen_${save_name}"
tmp_save_dir="${save_root}/tmp_save_dir_screen_${save_name}"
tsb_dir="${save_root}/tsb_dir_screen_${save_name}"
mkdir -p ${save_dir}
mkdir -p ${tmp_save_dir}
mkdir -p ${tsb_dir}
n_gpu=1
MASTER_PORT=10063
finetune_mol_model="unimol_pth/mol_pre_no_h_220816.pt" # unimol pretrained mol model
finetune_pocket_model="unimol_pth/pocket_pre_220816.pt" # unimol pretrained pocket model


batch_size=6
batch_size_valid=12
epoch=25
dropout=0.0
warmup=0.06
update_freq=1
dist_threshold=8.0
recycling=3
lr=1e-4

export NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=true
CUDA_VISIBLE_DEVICES="0" python  $(which unicore-train) $data_path --user-dir unimol --train-subset train --valid-subset valid \
       --num-workers 0 --ddp-backend=c10d \
       --task train_task --loss rank_softmax --arch protein_ranking  \
       --max-pocket-atoms 256 \
       --optimizer adam --adam-betas "(0.9, 0.999)" --adam-eps 1e-8 --clip-norm 1.0 \
       --lr-scheduler polynomial_decay --lr $lr --warmup-ratio $warmup --max-epoch $epoch --batch-size $batch_size --batch-size-valid $batch_size_valid \
       --fp16 --fp16-init-scale 4 --fp16-scale-window 256 --update-freq $update_freq --seed 1 \
       --tensorboard-logdir $tsb_dir \
       --log-interval 100 --log-format simple \
       --validate-interval 1 \
       --best-checkpoint-metric valid_bedroc --patience 2000 --all-gather-list-size 2048000 \
       --save-dir $save_dir --tmp-save-dir $tmp_save_dir --keep-best-checkpoints 10 --keep-last-epochs 10 \
       --find-unused-parameters \
       --maximize-best-checkpoint-metric \
       --finetune-mol-model $finetune_mol_model \
       --valid-set CASF \
       --max-lignum 16 \
       --protein-similarity-thres 1.0 