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

from core.generic_training_manager import GenericTrainingManager
import os
from PIL import Image
import pickle


class OCRManager(GenericTrainingManager):
    def __init__(self, params):
        super(OCRManager, self).__init__(params)
        if self.dataset is not None:
            self.params["model_params"]["vocab_size"] = len(self.dataset.charset)

    def generate_syn_line_dataset(self, name):
        """
        Generate synthetic line dataset from currently loaded dataset
        """
        dataset_name = list(self.params['dataset_params']["datasets"].keys())[0]
        path = os.path.join(os.path.dirname(self.params['dataset_params']["datasets"][dataset_name]), name)
        os.makedirs(path, exist_ok=True)
        charset = set()
        dataset = None
        gt = {
            "train": dict(),
            "valid": dict(),
            "test": dict()
        }
        for set_name in ["train", "valid", "test"]:
            set_path = os.path.join(path, set_name)
            os.makedirs(set_path, exist_ok=True)
            if set_name == "train":
                dataset = self.dataset.train_dataset
            elif set_name == "valid":
                dataset = self.dataset.valid_datasets["{}-valid".format(dataset_name)]
            elif set_name == "test":
                self.dataset.generate_test_loader("{}-test".format(dataset_name), [(dataset_name, "test"), ])
                dataset = self.dataset.test_datasets["{}-test".format(dataset_name)]

            samples = list()
            for sample in dataset.samples:
                for line_label in sample["label"].split("\n"):
                    for chunk in [line_label[i:i+100] for i in range(0, len(line_label), 100)]:
                        charset = charset.union(set(chunk))
                        if len(chunk) > 0:
                            samples.append({
                                "path": sample["path"],
                                "label": chunk,
                                "nb_cols": 1,
                            })

            for i, sample in enumerate(samples):
                ext = sample['path'].split(".")[-1]
                img_name = "{}_{}.jpeg".format(set_name, i, ext)
                img_path = os.path.join(set_path, img_name)

                img = dataset.generate_typed_text_line_image(sample["label"])
                Image.fromarray(img).save(img_path)
                gt[set_name][img_name] = {
                    "text": sample["label"],
                    "nb_cols": sample["nb_cols"] if "nb_cols" in sample else 1
                }
                if "line_label" in sample:
                    gt[set_name][img_name]["lines"] = sample["line_label"]

        with open(os.path.join(path, "labels.pkl"), "wb") as f:
            pickle.dump({
                "ground_truth": gt,
                "charset": sorted(list(charset)),
            }, f)
            
            
            
    def generate_syn_para_dataset_alternative(self, name, lines=0):
        """
        Alternative version with clearer chunk naming convention.
        Creates files like: original_name_1.jpeg, original_name_2.jpeg, etc.
        """
        dataset_name = list(self.params['dataset_params']["datasets"].keys())[0]
        path = os.path.join(os.path.dirname(self.params['dataset_params']["datasets"][dataset_name]), name)
        os.makedirs(path, exist_ok=True)
        charset = set()
        dataset = None
        gt = {
            "train": dict(),
            "valid": dict(),
            "test": dict()
        }
        
        for set_name in ["train", "valid", "test"]:
            set_path = os.path.join(path, set_name)
            os.makedirs(set_path, exist_ok=True)
            if set_name == "train":
                dataset = self.dataset.train_dataset
            elif set_name == "valid":
                dataset = self.dataset.valid_datasets["{}-valid".format(dataset_name)]
            elif set_name == "test":
                self.dataset.generate_test_loader("{}-test".format(dataset_name), [(dataset_name, "test"), ])
                dataset = self.dataset.test_datasets["{}-test".format(dataset_name)]

            global_img_counter = 0
            
            for sample_idx, sample in enumerate(dataset.samples):
                temp_sample = sample["label"]
                sample_lines = temp_sample.split("\n")
                
                # Get the original filename without extension
                original_path = sample["path"]
                ext = original_path.split(".")[-1]
                
                if lines != 0 and len(sample_lines) > lines:
                    # Split the sample into chunks of 'lines' lines each
                    chunk_idx = 1
                    for i in range(0, len(sample_lines), lines):
                        chunk_lines = sample_lines[i:i + lines]
                        chunk_text = "\n".join(chunk_lines)
                        
                        # Create image name: setname_globalcounter_chunknum.ext
                        img_name = "{}_{}_{}.{}".format(set_name, sample_idx, chunk_idx, ext)
                        img_path = os.path.join(set_path, img_name)
                        
                        charset = charset.union(set(chunk_text))
                        
                        # Generate and save image
                        img = dataset.generate_typed_text_paragraph_image(texts=chunk_lines)
                        Image.fromarray(img).save(img_path)
                        
                        # Save ground truth
                        gt[set_name][img_name] = {
                            "text": chunk_text,
                            "nb_cols": 1
                        }
                        
                        chunk_idx += 1
                        global_img_counter += 1
                else:
                    # Use the original sample as-is (either lines=0 or sample has <= lines)
                    if lines != 0 and len(sample_lines) > lines:
                        temp_sample = "\n".join(sample_lines[:lines])
                        sample_lines = sample_lines[:lines]
                    
                    charset = charset.union(set(temp_sample))
                    
                    # Create standard image name
                    img_name = "{}_{}.{}".format(set_name, sample_idx, ext)
                    img_path = os.path.join(set_path, img_name)
                    
                    # Generate and save image
                    img = dataset.generate_typed_text_paragraph_image(texts=sample_lines)
                    Image.fromarray(img).save(img_path)
                    
                    # Save ground truth
                    gt[set_name][img_name] = {
                        "text": temp_sample,
                        "nb_cols": 1
                    }
                    
                    global_img_counter += 1

        with open(os.path.join(path, "labels.pkl"), "wb") as f:
            pickle.dump({
                "ground_truth": gt,
                "charset": sorted(list(charset)),
            }, f)