import os
import numpy as np
import math
import torch

# data_path = "/home/zhangyuhao/TAB/data/mustc.en-de/st_multi_feature_raw"
# vocab_file_name = "spm_unigram10000_st_share.vocab"
# # vocab_file_name = "spm_unigram10000_st_share.txt"
# vocab_file = open(data_path + "/" + vocab_file_name, "r", encoding="utf-8")
# vocab_line = vocab_file.readline()

# x_word_set = {"词": 0.0}
# y_word_set = {"word": 0.0}
# non_x_word_set = {"词": 1}
# non_y_word_set = {"word": 1}
# align_set = {"词word": [{"pair": ["词", "word"], "freq": 0.0}]}
x_word_set = {}
y_word_set = {}
non_x_word_set = {}
non_y_word_set = {}
align_set = {}
y_vocab_list = []
smooth_factor_for_pxpy = 0.1

my_args = {}
my_args["smooth_factor_for_pxpy"] = smooth_factor_for_pxpy

unit_root_path = "/home/zhangyuhao/TAB/data/mustc.en-de/st"
# unit_train_file_name = "train.km"
unit_train_file_name = "dev.km"
tgt_text_root_path = "/home/zhangyuhao/TAB/shanweiqiao/Fairseq-S2T/egs/mustc/st/my_script/0521_raw_multi_feature_not_fix_fbank_enc"
tgt_text_train_file_name = "my_output_text.dev"

unit_train_file = open(unit_root_path + "/" + unit_train_file_name, "r", encoding="utf-8")
tgt_text_train_file = open(tgt_text_root_path + "/" + tgt_text_train_file_name, "r", encoding="utf-8")

output_mi_file = open(tgt_text_root_path + "/mi_score_for_x.vocab", "w", encoding="utf-8")
output_log_file = open(tgt_text_root_path + "/mi_score_for_x.log", "w", encoding="utf-8")
my_args["output_log_file"] = output_log_file

unit_train_line = unit_train_file.readline()
tgt_text_train_line = tgt_text_train_file.readline()

print("\n#####\nstatic px, py, and pxy\n#####\n")

x_all_word_num = 0
y_all_word_num = 0
xy_all_word_num = 0
now_dealing_line = 0
while unit_train_line:
    unit_train_line_list = unit_train_line.strip("\n").strip(" ").split(" ")
    tgt_text_train_line_part = tgt_text_train_line.strip("\n").strip(" ").split("\t")[1]
    tgt_text_train_line_list = tgt_text_train_line_part.strip(" ").split(" ")
    print(f"\rnow_dealing_line is : {now_dealing_line}", end="")
    for item in unit_train_line_list:
        if item in x_word_set.keys():
            x_word_set[item] += 1
        else:
            x_word_set[item] = 1
        x_all_word_num += 1
    for item in tgt_text_train_line_list:
        if item in y_word_set.keys():
            y_word_set[item] += 1
        else:
            y_word_set[item] = 1
        y_all_word_num += 1
        if item not in y_vocab_list:
            y_vocab_list.append(item)
    for xitem in unit_train_line_list:
        for yitem in tgt_text_train_line_list:
            temp_key = str(xitem) + str(yitem)
            align_pair = [xitem, yitem]
            if temp_key in align_set.keys():
                align_set_list = align_set[temp_key]
                has_keys = False
                for idx in range(len(align_set_list)):
                    if align_set_list[idx]["pair"] == align_pair:
                        align_set_list[idx]["freq"] += 1
                        has_keys = True
                if not has_keys:
                    align_set_dict = {"pair": align_pair, "freq": 1}
                    align_set_list.append(align_set_dict)
            else:
                align_set_list = []
                align_set_dict = {"pair": align_pair, "freq": 1}
                align_set_list.append(align_set_dict)
            
            align_set[temp_key] = align_set_list
            xy_all_word_num += 1

    unit_train_line = unit_train_file.readline()
    tgt_text_train_line = tgt_text_train_file.readline()
    now_dealing_line += 1

x_word_set["all_word_num"] = x_all_word_num
y_word_set["all_word_num"] = y_all_word_num
align_set["all_word_num"] = xy_all_word_num

unit_train_file.close()
tgt_text_train_file.close()

x_prob_sum = 0
for key in x_word_set.keys():
    if key != "all_word_num":
        x_word_set[key] = np.float128(x_word_set[key]) / np.float128(x_word_set["all_word_num"])
        x_prob_sum += x_word_set[key]
my_args["x_prob_sum"] = x_prob_sum

y_prob_sum = 0
for key in y_word_set.keys():
    if key != "all_word_num":
        y_word_set[key] = np.float128(y_word_set[key]) / np.float128(y_word_set["all_word_num"])
        y_prob_sum += y_word_set[key]
my_args["y_prob_sum"] = y_prob_sum

for key in align_set.keys():
    if key != "all_word_num":
        align_set_list = align_set[key]
        for idx in range(len(align_set_list)):
            align_set_list[idx]["freq"] = np.float128(align_set_list[idx]["freq"]) / np.float128(align_set["all_word_num"])
        align_set[key] = align_set_list

for key in x_word_set.keys():
    if key != "all_word_num":
        non_x_word_set[key] = x_prob_sum - x_word_set[key]

for key in y_word_set.keys():
    if key != "all_word_num":
        non_y_word_set[key] = y_prob_sum - y_word_set[key]

# _ = x_word_set.pop("all_word_num")
# _ = y_word_set.pop("all_word_num")
# _ = align_set.pop("all_word_num")

# test_x = 0
# test_y = 0
# test_xy = 0
# for key in x_word_set.keys():
#     if key != "all_word_num":
#         test_x += x_word_set[key]
# for key in y_word_set.keys():
#     if key != "all_word_num":
#         test_y += y_word_set[key]
# for key in align_set.keys():
#     if key != "all_word_num":
#         align_set_list = align_set[key]
#         for idx in range(len(align_set_list)):
#             test_xy += align_set_list[idx]["freq"]

class mi_class:
    def __init__(self, x_word_set, y_word_set, align_set, args):
        self.x_word_set = x_word_set
        self.y_word_set = y_word_set
        self.align_set = align_set
        self.smooth_factor = args["smooth_factor_for_pxpy"]
        self.x_prob_sum = args["x_prob_sum"]
        self.y_prob_sum = args["y_prob_sum"]
        self.output_log_file = my_args["output_log_file"]

    def func_px(self, word):
        prob = self.x_word_set[word]
        prob_list = [self.x_prob_sum - prob, prob]
        return prob_list

    def func_py(self, word):
        prob = self.y_word_set[word]
        prob_list = [self.y_prob_sum - prob, prob]
        return prob_list

    def func_pxy(self, wordx, wordy):
        temp_list = [wordx, wordy]
        prob = 0
        prob_list = [0 for i in range(4)]
        align_set_line = 0
        for str_item in align_set.keys():
            # print("\ralign_set_line is : {:.1f}w".format(align_set_line / 100000), end="")
            # if align_set_line % 10000 == 0:
            #     print(f"\ralign_set_line is : {align_set_line / 10000}w", end="")
            if str_item == "all_word_num":
                continue
            align_set_list = align_set[str_item]
            for idx in range(len(align_set_list)):
                temp_pair = align_set_list[idx]["pair"]
                if temp_pair[0] != wordx and temp_pair[1] != wordy:
                    prob_list[0] = prob_list[0] + align_set_list[idx]["freq"]
                elif temp_pair[0] == wordx and temp_pair[1] != wordy:
                    prob_list[1] = prob_list[1] + align_set_list[idx]["freq"]
                elif temp_pair[0] != wordx and temp_pair[1] == wordy:
                    prob_list[2] = prob_list[2] + align_set_list[idx]["freq"]
                elif temp_pair[0] == wordx and temp_pair[1] == wordy:
                    prob_list[3] = prob_list[3] + align_set_list[idx]["freq"]
            align_set_line += 1
        return prob_list

    def mi_function_paper(self, xitem, yset):
        mi_cross_yset = 0
        # prob_tag_list = [[False, False], [True, False], [False, True], [True, True]]
        prob_tag_list = [[0, 0], [1, 0], [0, 1], [1, 1]]
        now_dealing_line_y = 0
        for yitem in yset:
            print(f"now_dealing_line cross y vocab is : ({now_dealing_line_y} / {len(self.y_word_set)})")
            prob_for_word = 0
            px_list = self.func_px(xitem)
            py_list = self.func_py(yitem)
            pxy_list = self.func_pxy(xitem, yitem)
            for temp_tag in prob_tag_list:
                px = px_list[temp_tag[0]]
                py = py_list[temp_tag[1]]
                pxpy = px + py + self.smooth_factor
                pxy = pxy_list[temp_tag[1] * 2 + temp_tag[0]]
                if pxy != 0:
                    temp_prob = pxy * math.log(pxy / pxpy)
                else:
                    # print(f"pxy is : {pxy}")
                    # print(f"pxpy is : {pxpy}")
                    # print(f"px_list is : {px_list}")
                    # print(f"py_list is : {py_list}")
                    # print(f"pxy_list is : {pxy_list}")
                    # print(f"temp_tag is : {temp_tag}")
                    # print(self.x_word_set[xitem])
                    # print(f"xitem is : {xitem}")
                    log_line = str(pxy) + "\t" + str(pxpy) + "\t" + str(px_list) + "\t" + str(py_list) + "\t" + str(pxy_list) + "\t" + str(temp_tag) + "\t" + str(xitem) + str(self.x_word_set[xitem])
                    self.output_log_file.write(log_line + "\n")
                prob_for_word += temp_prob
            mi_cross_yset += prob_for_word
            now_dealing_line_y += 1
        return mi_cross_yset

    def mi_function_for_word(self, xitem, yitem):
        px_list = self.func_px(xitem)
        py_list = self.func_py(yitem)
        pxy_list = self.func_pxy(xitem, yitem)
        px = px_list[1]
        py = py_list[1]
        pxpy = px * py + self.smooth_factor
        pxy = pxy_list[3]
        prob_for_word = pxy * math.log(pxy / pxpy)
        return prob_for_word

print("\n\n#####\ncompute MI score in x vocab\n#####\n")

print(f"\nlength of align_set is : {len(align_set)}\n")

mi_for_unit = mi_class(x_word_set, y_word_set, align_set, my_args)

now_dealing_line_x = 0
for x_word in x_word_set.keys():
    # print(f"\rnow_dealing_line is : {now_dealing_line}", end="")
    print(f"now_dealing_line cross x vocab is : ({now_dealing_line_x} / {len(x_word_set)})")
    x_mi_for_yset = mi_for_unit.mi_function_paper(x_word, y_vocab_list)
    output_mi_file.write(str(x_word) + "\t" + str(x_mi_for_yset) + "\n")
    now_dealing_line_x += 1

output_mi_file.close()