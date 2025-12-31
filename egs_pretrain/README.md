# 预训练相关脚本

对于每个语种，步骤均如下：

1. 在ST数据集学习词表
2. 在Librispeech数据集上训练ASR模型（词表用步骤1学到的）
3. 将上述ASR模型进一步在MuST-C的ASR数据上微调（最终得到的ASR模型用于初始化Audio Encoder）
4. 在WMT/OPUS100数据集上训练MT模型（词表用步骤1学到的）
5. 将上述MT模型进一步在MuST-C的MT数据上微调（最终得到的MT模型用于初始化MT Encoder和MT Decoder）

对于en-de和en-dr方向，上述步骤均已完成，词表和用于初始化的模型均已给出。

该README中的流程以en-de为例。首先，把egs_pretrain放到TAB/Fairseq-S2T目录下

## 1 在ST数据集学习词表
```bash
cd ~/TAB/Fairseq-S2T/egs_pretrain/mustc/st
ln -s path/to/mustc_root/ende ~/TAB/data/mustc.en-de # 这样做的原理是run.sh会从后面那个路径找到原始数据（org_data_dir），以进行处理
bash run.sh --tgt_lang de --use_specific_dict 0
```
其中，`use_specific_dict`设为0，代表不用现有的词表，而是从头学词表。

上述命令在学习词表的同时，也提取了MusT-C en-de数据集的Fbank特征，运行完之后，目录如下所示： 
```bash
ls ~/TAB/data/mustc.en-de/st
config_share.yaml  dev.tsv      spm_unigram10000_st_share.model  spm_unigram10000_st_share.vocab  tst-COMMON.en
dev.en             fbank80.zip  spm_unigram10000_st_share.txt    train.tsv                        tst-COMMON.tsv
```
其中，`spm_unigram10000_st_share.*`就是词表相关文件，后面步骤如果需要使用该词表，就设置`use_specific_dict`为1，以及把`specific_dir`设置为包含这三个文件的路径（在这个例子中就是`~/TAB/data/mustc.en-de/st`）。代表不需要再学词表，而是使用`specific_dir`路径下的词表。

如果不进行预训练的话，在这个阶段就可以直接训练ST模型了。
```bash
bash run.sh --stage 1 --stop_stage 1 --tgt_lang de --train_config xxx --exp_tag xxx --gpu_num 4 --max_tokens 20000 --update_freq 4
```

## 2 在Librispeech数据集上训练ASR模型
```bash
cd ~/TAB/Fairseq-S2T/egs_pretrain/librispeech/asr
ln -s path/to/librispeech ~/TAB/data/librispeech # 这样做的原理是run.sh会从后面那个路径找到原始数据（org_data_dir），以进行处理

# 修改librispeech/asr/run.sh中的specific_dir为ST数据中学到词表的路径，如~/TAB/data/mustc.en-de/st

# 提取Fbank特征
bash run.sh --stage 0 --stop_stage 0

# 训练模型，需要修改gpu_num * update_freq * max_tokens = 80w。会自动早停，一般50~100轮都是正常的
bash run.sh --stage 1 --stop_stage 1 --train_config big_conformer_ctc

# 训练之后，模型保存在~/TAB/checkpoints/librispeech/asr/EXP_NAME
# 进行解码，验证预训练模型准确性。脚本会自动进行检查点平均，然后解码。dev-clean,dev-other,test-clean,test-other的WER在5~10左右是正常的
bash run.sh --stage 2 --stop_stage 2 --exp_name EXP_NAME
```

## 3 将上述ASR模型进一步在MuST-C的ASR数据上微调
```bash
cd ~/TAB/Fairseq-S2T/egs_pretrain/mustc/asr
ln -s path/to/mustc_root/ende ~/TAB/data/mustc.en-de

# 修改mustc/asr/run.sh中的specific_dir为ST数据中学到词表的路径，如~/TAB/data/mustc.en-de/st

# 生成MuST-C的ASR数据（Fbank特征和源语言文本。如果之前的ST阶段提取过MuST-C的Fbank特征，这一步会省略提特征的步骤，很快就完事）
bash run.sh --stage 0 --stop_stage 0

# 修改mustc/asr/conf/big_conformer_ctc.yaml中的load-pretrained-encoder-from和load-pretrained-decoder-from都改成librispeech训练的ASR模型路径（EXP_NAME中的avg_checkpoint10.pt）

# 训练模型，需要修改gpu_num * update_freq * max_tokens = 32w
bash run.sh --stage 1 --stop_stage 1 --train_config big_conformer_ctc

# 解码
bash run.sh --stage 2 --stop_stage 2 --exp_name EXP_NAME

# 解码过程中会自动检查点平均，用avg_checkpoint10.pt做后续ST模型的初始化
```

## 4 在WMT/OPUS100数据集上训练MT模型（词表用步骤1学到的）
```bash
cd ~/TAB/Fairseq-S2T/egs_pretrain/wmt16/mt

# 修改wmt16/mt/run.sh中的specific_dir为ST数据中学到词表的路径，如~/TAB/data/mustc.en-de/st

ln -s path/to/wmt_or_opus100 ~/TAB/data/pt_mt_data

# pt_mt_data目录中需要有源语言、目标语言的训练集、验证集、测试集文本，一共6个文件
# 如train_wmt16.en, dev.de, test_wmt16.de等
# 修改run.sh中的train_subset,valid_subset,trans_subset分别为三个集合的文件前缀
# 如：train_subset=train_wmt16, valid_subset=dev, trans_subset=test_wmt16
# 修改src_lang和tgt_lang分别为源语言和目标语言，如en和de

# 数据预处理
bash run.sh --stage 0 --stop_stage 0 --dataset pt_mt_data

# 训练模型，需要修改gpu_num * update_freq * max_tokens 约等于 32k
bash run.sh --stage 1 --stop_stage 1 --train_config base

# 解码
bash run.sh --stage 2 --stop_stage 2 --exp_name EXP_NAME
```

## 5 将上述MT模型进一步在MuST-C的MT数据上微调
```bash
cd ~/TAB/Fairseq-S2T/egs_pretrain/mustc/mt
# 修改mustc/mt/run.sh中的specific_dir为ST数据中学到词表的路径，如~/TAB/data/mustc.en-de/st

ln -s path/to/mustc_root/ende ~/TAB/data/mustc.en-de

# 修改src_lang和tgt_lang分别为源语言和目标语言，如en和de
bash run.sh --stage 0 --stop_stage 0

# 修改mustc/mt/conf/base.yaml中的load-pretrained-encoder-from和load-pretrained-decoder-from都改成预训练的MT模型路径（EXP_NAME中的avg_checkpoint10.pt）

# 训练模型，需要修改gpu_num * update_freq * max_tokens = 32w
bash run.sh --stage 1 --stop_stage 1 --train_config base

# 解码
bash run.sh --stage 2 --stop_stage 2 --exp_name EXP_NAME
# 解码过程中会自动检查点平均，用avg_checkpoint10.pt做后续ST模型的初始化
```

## 关于提取Unit
与提取Fbank不同，Unit是直接从wav中提取出来的，所以设`use_raw_audio`参数为1，表示不提取Fbank特征，只提取每条数据对应的wav路径。
```bash
cd ~/TAB/Fairseq-S2T/egs_pretrain/mustc/st
ln -s path/to/mustc_root/ende ~/TAB/data/mustc.en-de
bash run.sh --tgt_lang de --use_raw_audio 1 --data_dir ~/TAB/data/mustc.en-de/st_raw
```

运行完之后，目录如下所示： 
```bash
ls ~/TAB/data/mustc.en-de/st_raw
config_share.yaml  dev.tsv      spm_unigram10000_st_share.model  spm_unigram10000_st_share.vocab  tst-COMMON.en
dev.en              spm_unigram10000_st_share.txt    train.tsv                        tst-COMMON.tsv
```
这里的tsv文件和~/TAB/data/mustc.en-de/st中的tsv每条数据是对应的，只不过前者对应的是wav路径，后者对应的是Fbank路径。

得到每条数据的wav路径，就可以用之前的脚本进一步提取每条数据的Unit特征了。

## 其他
* 一些之前的实验表格：https://docs.qq.com/sheet/DTUluVUJkamVMZVdI?tab=qexoyp

