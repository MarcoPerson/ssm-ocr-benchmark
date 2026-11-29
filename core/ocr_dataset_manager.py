#  Copyright Université de Rouen Normandie (1), INSA Rouen (2),
#  tutelles du laboratoire LITIS (1 et 2)
#  contributors :
#  - Denis Coquenet
#
#
#  This software is a computer program written in Python  whose purpose is to
#  provide public implementation of deep learning works, in pytorch.
#
#  This software is governed by the CeCILL-C license under French law and
#  abiding by the rules of distribution of free software.  You can  use,
#  modify and/ or redistribute the software under the terms of the CeCILL-C
#  license as circulated by CEA, CNRS and INRIA at the following URL
#  "http://www.cecill.info".
#
#  As a counterpart to the access to the source code and  rights to copy,
#  modify and redistribute granted by the license, users are provided only
#  with a limited warranty  and the software's author,  the holder of the
#  economic rights,  and the successive licensors  have only  limited
#  liability.
#
#  In this respect, the user's attention is drawn to the risks associated
#  with loading,  using,  modifying and/or developing or reproducing the
#  software by the user in light of its specific status of free software,
#  that may mean  that it is complicated to manipulate,  and  that  also
#  therefore means  that it is reserved for developers  and  experienced
#  professionals having in-depth computer knowledge. Users are therefore
#  encouraged to load and test the software's suitability as regards their
#  requirements in conditions enabling the security of their systems and/or
#  data to be ensured and,  more generally, to use and operate it in the
#  same conditions as regards security.
#
#  The fact that you are presently reading this means that you have had
#  knowledge of the CeCILL-C license and that you accept its terms.
from core.generic_dataset_manager import DatasetManager, GenericDataset
from core.utils import pad_images, pad_image_width_right, pad_image_width_random, pad_sequences_1D, pad_image
from core.utils import randint, rand_uniform, randint_with_bias
from core.generic_dataset_manager import apply_preprocessing
from core.ocr_utils import LM_str_to_ind
import random
import cv2
import os
import copy
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont


class OCRDatasetManager(DatasetManager):
    """
    Specific class to handle OCR/HTR tasks
    """

    def __init__(self, params):
        super(OCRDatasetManager, self).__init__(params)

        self.charset = params["charset"]
        print(self.charset)

        if "synthetic_data" in self.params["config"] and self.params["config"]["synthetic_data"] and "config" in self.params["config"]["synthetic_data"]:
            self.char_only_set = self.charset.copy()
            for token in self.params.get("remove_for_synthetic", []):
                if token in self.char_only_set:
                    self.char_only_set.remove(token)
            for token in ["\n", ]:
                if token in self.char_only_set:
                    self.char_only_set.remove(token)
            self.params["config"]["synthetic_data"]["config"]["valid_fonts"] = get_valid_fonts(
                self.char_only_set, self.params["config"]["synthetic_data"]["config"].get("fonts_dir", "Fonts"))
            print(self.params["config"]["synthetic_data"]["config"]["valid_fonts"])

        self.tokens = {
            "pad": params["config"]["padding_token"],
        }
        if self.params["config"]["charset_mode"].lower() == "ctc":
            self.tokens["blank"] = len(self.charset)
            self.tokens["pad"] = self.tokens["pad"] if self.tokens["pad"] else len(self.charset) + 1
            self.params["config"]["padding_token"] = self.tokens["pad"]
        elif self.params["config"]["charset_mode"] == "seq2seq":
            self.tokens["end"] = len(self.charset)
            self.tokens["start"] = len(self.charset) + 1
            self.tokens["pad"] = self.tokens["pad"] if self.tokens["pad"] else len(self.charset) + 2
            self.params["config"]["padding_token"] = self.tokens["pad"]


    def apply_specific_treatment_after_dataset_loading(self, dataset):
        dataset.charset = self.charset
        dataset.tokens = self.tokens
        dataset.convert_labels()
        if "padding" in dataset.params["config"] and dataset.params["config"]["padding"]["min_height"] == "max":
            dataset.params["config"]["padding"]["min_height"] = max([s["img"].shape[0] for s in self.train_dataset.samples])
        if "padding" in dataset.params["config"] and dataset.params["config"]["padding"]["min_width"] == "max":
            dataset.params["config"]["padding"]["min_width"] = max([s["img"].shape[1] for s in self.train_dataset.samples])


class OCRDataset(GenericDataset):
    """
    Specific class to handle OCR/HTR datasets
    """

    def __init__(self, params, set_name, custom_name, paths_and_sets):
        super(OCRDataset, self).__init__(params, set_name, custom_name, paths_and_sets)
        self.charset = None
        self.tokens = None
        self.reduce_dims_factor = np.array([params["config"]["height_divisor"], params["config"]["width_divisor"], 1])
        self.collate_function = OCRCollateFunction
        self.synthetic_id = 0
        
        # Charger les lignes synthétiques une seule fois pour éviter la relecture constante
        self.synthetic_text_lines = None
        if "synthetic_data" in self.params["config"] and self.params["config"]["synthetic_data"] and self.set_name == "train":
            train_synthetic_path = self.params["config"]["synthetic_data"].get("train_synthetic_path", None)
            if train_synthetic_path and os.path.exists(train_synthetic_path):
                try:
                    print(f"[INFO] Loading synthetic text lines from {train_synthetic_path}...")
                    with open(train_synthetic_path, 'r', encoding='utf-8') as f:
                        self.synthetic_text_lines = [line.strip() for line in f if line.strip()]
                    print(f"[INFO] Loaded {len(self.synthetic_text_lines)} lines for synthetic generation")
                except Exception as e:
                    print(f"[WARNING] Failed to load synthetic text file: {e}")
                    self.synthetic_text_lines = None

    def __getitem__(self, idx):
        sample = copy.deepcopy(self.samples[idx])

        if not self.load_in_memory:
            sample["img"] = self.get_sample_img(idx)
            sample = apply_preprocessing(sample, self.params["config"]["preprocessings"])

        if "synthetic_data" in self.params["config"] and self.params["config"]["synthetic_data"] and self.set_name == "train":
            sample = self.generate_synthetic_data(sample)

        # Data augmentation
        sample["img"], sample["applied_da"] = self.apply_data_augmentation(sample["img"])

        if "max_size" in self.params["config"] and self.params["config"]["max_size"]:
            max_ratio = max(sample["img"].shape[0] / self.params["config"]["max_size"]["max_height"], sample["img"].shape[1] / self.params["config"]["max_size"]["max_width"])
            if max_ratio > 1:
                new_h, new_w = int(np.ceil(sample["img"].shape[0] / max_ratio)), int(np.ceil(sample["img"].shape[1] / max_ratio))
                sample["img"] = cv2.resize(sample["img"], (new_w, new_h))
                
        # Normalization if requested 
        if "normalize" in self.params["config"] and self.params["config"]["normalize"]:
            sample["img"] = (sample["img"] - self.mean) / self.std
            
        sample["img_shape"] = sample["img"].shape # Original shape after some initial processing/DA
        sample["img_reduced_shape"] = np.ceil(sample["img_shape"] / self.reduce_dims_factor).astype(int)

        # Padding to handle CTC requirements
        if self.set_name == "train":
            max_label_len = 0
            height = 1
            ctc_padding = False
            if "CTC_line" in self.params["config"]["constraints"]:
                max_label_len = sample["label_len"]
                ctc_padding = True
            if ctc_padding and 2 * max_label_len + 1 > sample["img_reduced_shape"][1]*height:
                sample["img"] = pad_image_width_right(sample["img"], int(np.ceil((2 * max_label_len + 1) / height) * self.reduce_dims_factor[1]), self.padding_value)
                sample["img_shape"] = sample["img"].shape
                sample["img_reduced_shape"] = np.ceil(sample["img_shape"] / self.reduce_dims_factor).astype(int)
            sample["img_reduced_shape"] = [max(1, t) for t in sample["img_reduced_shape"]]

        sample["img_position"] = [[0, sample["img_shape"][0]], [0, sample["img_shape"][1]]]
        # Padding constraints to handle model needs
        if "padding" in self.params["config"] and self.params["config"]["padding"]:
            if self.set_name == "train" or not self.params["config"]["padding"]["train_only"]:
                min_pad = self.params["config"]["padding"]["min_pad"]
                max_pad = self.params["config"]["padding"]["max_pad"]
                pad_width = randint(min_pad, max_pad) if min_pad is not None and max_pad is not None else None
                pad_height = randint(min_pad, max_pad) if min_pad is not None and max_pad is not None else None

                sample["img"], sample["img_position"] = pad_image(sample["img"], padding_value=self.padding_value,
                                          new_width=self.params["config"]["padding"]["min_width"],
                                          new_height=self.params["config"]["padding"]["min_height"],
                                          pad_width=pad_width,
                                          pad_height=pad_height,
                                          padding_mode=self.params["config"]["padding"]["mode"],
                                          return_position=True)
        sample["img_reduced_position"] = [np.ceil(p / factor).astype(int) for p, factor in zip(sample["img_position"], self.reduce_dims_factor[:2])]
        return sample


    def convert_labels(self):
        """
        Label str to token at character level
        """
        for i in range(len(self.samples)):
            self.samples[i] = self.convert_sample_labels(self.samples[i])

    def convert_sample_labels(self, sample):
        label = sample["label"]
        line_labels = label.split("\n")
        full_label = label
        word_labels = label.replace("\n", " ").replace("  ", " ").split(" ")

        sample["label"] = full_label
        sample["token_label"] = LM_str_to_ind(self.charset, full_label)
        if "add_eot" in self.params["config"]["constraints"]:
            sample["token_label"].append(self.tokens["end"])
        sample["label_len"] = len(sample["token_label"])
        if "add_sot" in self.params["config"]["constraints"]:
            sample["token_label"].insert(0, self.tokens["start"])

        sample["line_label"] = line_labels
        sample["token_line_label"] = [LM_str_to_ind(self.charset, l) for l in line_labels]
        sample["line_label_len"] = [len(l) for l in line_labels]
        sample["nb_lines"] = len(line_labels)

        sample["word_label"] = word_labels
        sample["token_word_label"] = [LM_str_to_ind(self.charset, l) for l in word_labels]
        sample["word_label_len"] = [len(l) for l in word_labels]
        sample["nb_words"] = len(word_labels)
        return sample

    def generate_synthetic_data(self, sample):
        config = self.params["config"]["synthetic_data"]
        if config.get("mode") == "para_hw_to_printed":
            return self.generate_synthetic_paragraph_sample(sample)
        raise NotImplementedError("Unknown synthetic_data mode: {}".format(config.get("mode")))

    def get_syn_max_lines(self):
        return self.params["config"]["synthetic_data"]["max_nb_lines"]

    def generate_random_paragraph(self, nb_lines_per_page, sampleOri, max_chars_per_line=100):
        proba = random.random()
        
        #     # Original behavior: generate random characters


        
        config = self.params["config"]["synthetic_data"]
        if config.get("use_wiki", True) == False or proba < 0.5:
            return sampleOri
        
        if proba < 1:
            # Utiliser les lignes préchargées au lieu de relire le fichier
            if self.synthetic_text_lines is None or len(self.synthetic_text_lines) == 0:
                # Fallback si le fichier n'a pas été chargé (ne devrait pas arriver en principe)
                print("[WARNING] Synthetic text lines not loaded, using original sample")
                return sampleOri

            all_lines = self.synthetic_text_lines

            generated_lines = []
            for _ in range(nb_lines_per_page):
                # Randomly select a line from the loaded file
                chosen_line = random.choice(all_lines)

                # Truncate the line if it exceeds max_char_prediction
                if len(chosen_line) > max_chars_per_line:
                    line_to_add = chosen_line[:max_chars_per_line]
                else:
                    line_to_add = chosen_line
                generated_lines.append(line_to_add) #generated_lines.append(line_to_add)

            return '\n'.join(generated_lines)
        else:
            # New behavior: use sampleOri and shuffle words
            lines = sampleOri.split('\n')
            shuffled_lines = []
            
            for line in lines:
                if line.strip():  # Skip empty lines
                    words = line.split()
                    random.shuffle(words)
                    shuffled_lines.append(' '.join(words))
                else:
                    shuffled_lines.append(line)  # Keep empty lines as is
            
            # Take only the requested number of lines
            result_lines = shuffled_lines[:nb_lines_per_page]
            random.shuffle(result_lines)
            
            # If we need more lines than available, repeat the process
            
            return '\n'.join(result_lines)
    
    def generate_synthetic_paragraph_sample(self, sampleOri):
        config = self.params["config"]["synthetic_data"]
        if( random.random() < config.get("real_data_proba", 0)):
            return sampleOri
        
        max_nb_lines_per_page = self.get_syn_max_lines()
        sample = {
            "name": "synthetic_data_{}".format(self.synthetic_id),
            "path": None
        }
        self.synthetic_id += 1
        
        nb_lines_per_page = randint_with_bias(
            config["min_nb_lines"],
            max_nb_lines_per_page + 1,      # exclusive upper bound
            max_nb_lines_per_page,      # biased value (the true max)
            bias_prob=0.3               # 40% chance
        )

        temp_sample = self.generate_random_paragraph(nb_lines_per_page, sampleOri["label"], config.get("max_chars_per_line", 100))
        sample["img"] = self.generate_typed_text_paragraph_image(texts=temp_sample.split("\n"))
        sample["label"] = temp_sample
        sample["unchanged_label"] = temp_sample
        sample["nb_cols"] = 1

        sample = self.convert_sample_labels(sample)
        return sample


    def generate_typed_text_line_image(self, text):
        return generate_typed_text_line_image(text, self.params["config"]["synthetic_data"]["config"])
    
	#	)

        
                        
    #         # Create weighted font selection favoring handwritten-mix fonts
            
    #             else:
            
    #         # Weighted random selection
            

            
                


    
    def generate_typed_text_paragraph_image(self, texts, padding_value=255, max_pad_left_ratio=0.1, same_font_size=True):
        config = self.params["config"]["synthetic_data"]["config"]
        preprocessings = self.params["config"]["preprocessings"]
        
        if same_font_size:
            images = list()
            txt_color = config["text_color_default"]
            bg_color = config["background_color_default"]
                        
            # Create weighted font selection favoring handwritten-mix fonts
            fonts = config["valid_fonts"]
            weights = []
            handwritten_weight = 5.0  # Adjust this value to increase/decrease bias
            normal_weight = 1.0
            
            for font_path in fonts:
                if "handwritten-mix" in font_path.lower():
                    weights.append(handwritten_weight)
                else:
                    weights.append(normal_weight)
            
            # Weighted random selection
            import random
            font_path = random.choices(fonts, weights=weights, k=1)[0]
            
            font_size = randint(config["font_size_min"], config["font_size_max"]+1)
            fnt = ImageFont.truetype(font_path, font_size)
            
            for text in texts:
                if text == '':
                    # Create blank image with padding based on average character height
                    left, top, right, bottom = fnt.getbbox('A')  # Use 'A' as reference character
                    text_height = bottom + top
                    
                    padding_top = int(rand_uniform(config["padding_top_ratio_min"], config["padding_top_ratio_max"])*text_height)
                    padding_bottom = int(rand_uniform(config["padding_bottom_ratio_min"], config["padding_bottom_ratio_max"])*text_height)
                    
                    # Create blank image with just vertical padding
                    blank_height = padding_top + padding_bottom
                    blank_width = 100  # Arbitrary small width for blank lines
                    blank_image = np.full((blank_height, blank_width, 3 if config["color_mode"] == "RGB" else 1), bg_color, dtype=np.uint8)
                    images.append(blank_image)
                else:
                    left, top, right, bottom = fnt.getbbox(text)
                    text_width = right - left
                    text_height = bottom + top
                    
                    padding_top = int(rand_uniform(config["padding_top_ratio_min"], config["padding_top_ratio_max"])*text_height)
                    padding_bottom = int(rand_uniform(config["padding_bottom_ratio_min"], config["padding_bottom_ratio_max"])*text_height)
                    padding_left = int(rand_uniform(config["padding_left_ratio_min"], config["padding_left_ratio_max"])*text_width)
                    padding_right = int(rand_uniform(config["padding_right_ratio_min"], config["padding_right_ratio_max"])*text_width)
                    padding = [padding_top, padding_bottom, padding_left, padding_right]
                    images.append(generate_typed_text_line_image_from_params(text, fnt, bg_color, txt_color, config["color_mode"], padding))
        else:
            images = [self.generate_typed_text_line_image(t) for t in texts]
        
        max_width = max([img.shape[1] for img in images])
        padded_images = [pad_image_width_random(img, max_width, padding_value=padding_value, max_pad_left_ratio=max_pad_left_ratio) for img in images]
        result = np.concatenate(padded_images, axis=0)
        
        # Apply preprocessings (including DPI conversion)
        result = self.synth_preprocessings(result, preprocessings)
        
        return result

    def synth_preprocessings(self, image, preprocessings):
        """Apply preprocessing steps to the generated image"""
        from PIL import Image
        
        for preprocessing in preprocessings:
            if preprocessing["type"] == "dpi":
                # Convert numpy array to PIL Image
                pil_img = Image.fromarray(image)
                
                # Calculate new dimensions based on DPI ratio
                source_dpi = preprocessing["source"]
                target_dpi = preprocessing["target"]
                scale_factor = target_dpi / source_dpi
                
                new_width = int(pil_img.width * scale_factor)
                new_height = int(pil_img.height * scale_factor)
                
                # Resample the image
                pil_img = pil_img.resize((new_width, new_height), Image.LANCZOS)
                image = np.array(pil_img)
                
            elif preprocessing["type"] == "to_RGB":
                # Convert grayscale to RGB if needed
                if len(image.shape) == 2:  # Grayscale
                    image = np.stack([image, image, image], axis=2)
                elif image.shape[2] == 1:  # Single channel
                    image = np.repeat(image, 3, axis=2)
        
        return image


class OCRCollateFunction:
    """
    Merge samples data to mini-batch data for OCR task
    """

    def __init__(self, config):
        self.img_padding_value = float(config["padding_value"])
        self.label_padding_value = config["padding_token"]
        self.config = config
        # Add a flag to determine which image processing path to use
        self.use_another_encoder = config.get("use_another_encoder", "default")
        
        # Get max character prediction length for fixed padding
        self.exact_padding = config.get("exact_padding", None)

    def __call__(self, batch_data):
        names = [batch_data[i]["name"] for i in range(len(batch_data))]
        ids = [batch_data[i]["name"].split("/")[-1].split("_")[-1].split(".")[0] for i in range(len(batch_data))]
        applied_da = [batch_data[i]["applied_da"] for i in range(len(batch_data))]

        labels = [batch_data[i]["token_label"] for i in range(len(batch_data))]
        
        if self.exact_padding is not None:
            labels = pad_sequences_1D(labels, padding_value=self.label_padding_value, max_length=self.exact_padding + 1)
        else:
            labels = pad_sequences_1D(labels, padding_value=self.label_padding_value)
            
        labels = torch.tensor(labels).long()
        reverse_labels = [[batch_data[i]["token_label"][0], ] + batch_data[i]["token_label"][-2:0:-1] + [batch_data[i]["token_label"][-1], ] for i in range(len(batch_data))]
        
        if self.exact_padding is not None:
            reverse_labels = pad_sequences_1D(reverse_labels, padding_value=self.label_padding_value, max_length=self.exact_padding)
        else:
            reverse_labels = pad_sequences_1D(reverse_labels, padding_value=self.label_padding_value)
            
        reverse_labels = torch.tensor(reverse_labels).long()
        labels_len = [batch_data[i]["label_len"] for i in range(len(batch_data))]

        raw_labels = [batch_data[i]["label"] for i in range(len(batch_data))]
        unchanged_labels = [batch_data[i]["unchanged_label"] for i in range(len(batch_data))]

        nb_cols = [batch_data[i]["nb_cols"] for i in range(len(batch_data))]
        nb_lines = [batch_data[i]["nb_lines"] for i in range(len(batch_data))]
        line_raw = [batch_data[i]["line_label"] for i in range(len(batch_data))]
        line_token = [batch_data[i]["token_line_label"] for i in range(len(batch_data))]
        pad_line_token = list()
        line_len = [batch_data[i]["line_label_len"] for i in range(len(batch_data))]
        for i in range(max(nb_lines)):
            current_lines = [line_token[j][i] if i < nb_lines[j] else [self.label_padding_value] for j in range(len(batch_data))]
            pad_line_token.append(torch.tensor(pad_sequences_1D(current_lines, padding_value=self.label_padding_value)).long())
            for j in range(len(batch_data)):
                if i >= nb_lines[j]:
                    line_len[j].append(0)
        line_len = [i for i in zip(*line_len)]

        nb_words = [batch_data[i]["nb_words"] for i in range(len(batch_data))]
        word_raw = [batch_data[i]["word_label"] for i in range(len(batch_data))]
        word_token = [batch_data[i]["token_word_label"] for i in range(len(batch_data))]
        pad_word_token = list()
        word_len = [batch_data[i]["word_label_len"] for i in range(len(batch_data))]
        for i in range(max(nb_words)):
            current_words = [word_token[j][i] if i < nb_words[j] else [self.label_padding_value] for j in range(len(batch_data))]
            pad_word_token.append(torch.tensor(pad_sequences_1D(current_words, padding_value=self.label_padding_value)).long())
            for j in range(len(batch_data)):
                if i >= nb_words[j]:
                    word_len[j].append(0)
        word_len = [i for i in zip(*word_len)]

        imgs = [batch_data[i]["img"] for i in range(len(batch_data))] # Raw images (NumPy arrays) from __getitem__

        if self.use_another_encoder == "default":
            # Logique pour CNN (padding et conversion en tenseur)
            padding_mode = self.config.get("padding_mode", "br") # Utiliser .get() pour une valeur par défaut
            imgs = pad_images(imgs, padding_value=self.img_padding_value, padding_mode=padding_mode)
            imgs = torch.tensor(imgs).float().permute(0, 3, 1, 2) # Assume HWC input, convert to CHW
        elif self.use_another_encoder == "vit":
            imgs = torch.stack(imgs)
        elif self.use_another_encoder == "cnn":
            imgs = torch.stack(imgs)

        # Conservation des shapes et positions si nécessaire pour d'autres traitements/logging,
        # Elles reflèteront les dimensions AVANT le prétraitement ViT, ou APRÈS le padding CNN.
        imgs_shape = [batch_data[i]["img_shape"] for i in range(len(batch_data))]
        imgs_reduced_shape = [batch_data[i]["img_reduced_shape"] for i in range(len(batch_data))]
        imgs_position = [batch_data[i]["img_position"] for i in range(len(batch_data))]
        imgs_reduced_position= [batch_data[i]["img_reduced_position"] for i in range(len(batch_data))]
        formatted_batch_data = {
            "names": names,
            "ids": ids,
            "nb_lines": nb_lines,
            "nb_cols": nb_cols,
            "labels": labels,
            "reverse_labels": reverse_labels,
            "raw_labels": raw_labels,
            "unchanged_labels": unchanged_labels,
            "labels_len": labels_len,
            "imgs": imgs,
            "imgs_shape": imgs_shape,
            "imgs_reduced_shape": imgs_reduced_shape,
            "imgs_position": imgs_position,
            "imgs_reduced_position": imgs_reduced_position,
            "line_raw": line_raw,
            "line_labels": pad_line_token,
            "line_labels_len": line_len,
            "nb_words": nb_words,
            "word_raw": word_raw,
            "word_labels": pad_word_token,
            "word_labels_len": word_len,
            "applied_da": applied_da
        }

        return formatted_batch_data


def generate_typed_text_line_image(text, config, bg_color=(255, 255, 255), txt_color=(0, 0, 0)):
    if text == "":
        text = " "
    if "text_color_default" in config:
        txt_color = config["text_color_default"]
    if "background_color_default" in config:
        bg_color = config["background_color_default"]

    # Create weighted font selection favoring handwritten-mix fonts
    fonts = config["valid_fonts"]
    weights = []
    handwritten_weight = 5.0  # Adjust this value to increase/decrease bias
    normal_weight = 1.0
    
    for font_path in fonts:
        if "handwritten-mix" in font_path.lower():
            weights.append(handwritten_weight)
        else:
            weights.append(normal_weight)
    
    # Weighted random selection
    import random
    font_path = random.choices(fonts, weights=weights, k=1)[0]
    
    font_size = randint(config["font_size_min"], config["font_size_max"]+1)

    fnt = ImageFont.truetype(font_path, font_size)
    
    left, top, right, bottom = fnt.getbbox(text)
    text_width = right - left
    text_height = bottom + top
    
    padding_top = int(rand_uniform(config["padding_top_ratio_min"], config["padding_top_ratio_max"])*text_height)
    padding_bottom = int(rand_uniform(config["padding_bottom_ratio_min"], config["padding_bottom_ratio_max"])*text_height)
    padding_left = int(rand_uniform(config["padding_left_ratio_min"], config["padding_left_ratio_max"])*text_width)
    padding_right = int(rand_uniform(config["padding_right_ratio_min"], config["padding_right_ratio_max"])*text_width)
    padding = [padding_top, padding_bottom, padding_left, padding_right]
    return generate_typed_text_line_image_from_params(text, fnt, bg_color, txt_color, config["color_mode"], padding)

# ):
#     """
#     Generate a typed text image from a string.


#         else:


        

#         # except Exception as e:


def generate_typed_text_line_image_from_params(text, font, bg_color, txt_color, color_mode, padding):
    padding_top, padding_bottom, padding_left, padding_right = padding
    
    left, top, right, bottom = font.getbbox(text)
    text_width = right - left
    text_height = bottom + top
    
    img_height = padding_top + padding_bottom + text_height
    img_width = padding_left + padding_right + text_width
    img = Image.new(color_mode, (img_width, img_height), color=bg_color)
    d = ImageDraw.Draw(img)
    d.text((padding_left, padding_bottom), text, font=font, fill=txt_color, spacing=0)
    return np.array(img)


def get_valid_fonts(alphabet=None, fonts_dir="Fonts"):
    valid_fonts = list()
    for fold_detail in os.walk(fonts_dir):
        if fold_detail[2]:
            for font_name in fold_detail[2]:
                if ".ttf" not in font_name:
                    continue
                font_path = os.path.join(fold_detail[0], font_name)
                to_add = True
                if alphabet is not None:
                    for char in alphabet:
                        if not char_in_font(char, font_path):
                            to_add = False
                            break
                    if to_add:
                        valid_fonts.append(font_path)
                else:
                    valid_fonts.append(font_path)
    return valid_fonts


def char_in_font(unicode_char, font_path):
    with TTFont(font_path) as font:
        for cmap in font['cmap'].tables:
            if cmap.isUnicode():
                if ord(unicode_char) in cmap.cmap:
                    return True
    return False

