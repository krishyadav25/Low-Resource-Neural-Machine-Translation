import os, sys, json, random
os.environ['USE_TF']='0';os.environ['USE_FLAX']='0';os.environ['TOKENIZERS_PARALLELISM']='false'
from pathlib import Path
import numpy as np, pandas as pd, torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments
from peft import LoraConfig, get_peft_model, TaskType
ROOT=Path('/kaggle/working/nmt_ddp_lora'); MODEL_ID='facebook/nllb-200-distilled-600M'
SEED=42;random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
train=pd.read_csv(ROOT/'train.csv').fillna('');val=pd.read_csv(ROOT/'val.csv').fillna('')
tok=AutoTokenizer.from_pretrained(MODEL_ID,src_lang='eng_Latn',tgt_lang='asm_Beng')
# NLLB labels need separate target truncation (do not rely on max_target_length in tokenizer call).
def tokenize(batch):
    inputs=tok(batch['en'],max_length=96,truncation=True)
    labels=tok(text_target=batch['as'],max_length=96,truncation=True)
    inputs['labels']=labels['input_ids'];return inputs
train_ds=Dataset.from_pandas(train,preserve_index=False).map(tokenize,batched=True,remove_columns=['en','as'])
val_ds=Dataset.from_pandas(val,preserve_index=False).map(tokenize,batched=True,remove_columns=['en','as'])
model=AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
model.config.use_cache=False
lora=LoraConfig(r=8,lora_alpha=16,lora_dropout=0.05,bias='none',task_type=TaskType.SEQ_2_SEQ_LM,target_modules=['q_proj','v_proj'])
model=get_peft_model(model,lora)
if int(os.environ.get('RANK','0'))==0: model.print_trainable_parameters()
args=Seq2SeqTrainingArguments(output_dir=str(ROOT/'checkpoints'),num_train_epochs=2,learning_rate=1e-4,
 per_device_train_batch_size=1,per_device_eval_batch_size=1,gradient_accumulation_steps=8,
 fp16=True,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},
 eval_strategy='epoch',save_strategy='epoch',save_total_limit=1,save_only_model=True,
 load_best_model_at_end=False,logging_steps=100,report_to='none',dataloader_num_workers=0,
 ddp_find_unused_parameters=False,seed=SEED,predict_with_generate=False)
trainer=Seq2SeqTrainer(model=model,args=args,train_dataset=train_ds,eval_dataset=val_ds,
 data_collator=DataCollatorForSeq2Seq(tok,model=model),processing_class=tok)
trainer.train()
trainer.save_model(str(ROOT/'final_adapter'))
if trainer.is_world_process_zero():
    tok.save_pretrained(str(ROOT/'final_adapter'))
    (ROOT/'training_metrics.json').write_text(json.dumps(trainer.state.log_history,indent=2,default=str))
    print('Saved adapter:',ROOT/'final_adapter')
