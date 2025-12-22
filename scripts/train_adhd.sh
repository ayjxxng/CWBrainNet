#!/bin/bash
python main.py \
gpu=0 \
dataset=ADHD \
model=cwbrainnet \
model.embed_dim=64 \
model.hid_dim=32 \
model.n_st_blocks=6 \
model.n_spat_blocks=2 \
model.temp_dmodel=16 \
model.temp_dim_factor=2 \
model.spec_dmodel=128 \
model.spec_dim_factor=1 \
model.spat_dmodel=64 \
model.spat_dim_factor=2 \
optimizer.lr=1e-4 \
optimizer.lr_scheduler.target_rate=1e-2 \
optimizer.weight_decay=1e-4 \
training.batch_size=64 \
training.patience=20 \
training.train_epochs=30
