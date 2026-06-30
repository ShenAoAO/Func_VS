import json
import os.path
import random
import math
from functools import lru_cache
from transformers import AutoTokenizer
import torch
from unicore.data import UnicoreDataset
import numpy as np
from . import data_utils
import rdkit
from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator
from multiprocessing import Pool
from tqdm import tqdm
from typing import Dict, List, Tuple
from torch.nn.utils.rnn import pad_sequence
def _split_go_by_type(go_types) -> Dict[str, List]:
    component_go = []
    function_go = []
    process_go = []
    for go_id, type_ in go_types.items():
        if type_ == 'Process':
            process_go.append(go_id)
        elif type_ == 'Component':
            component_go.append(go_id)
        elif type_ == 'Function':
            function_go.append(go_id)
        else:
            raise Exception('the type not supported.')

    go_terms_type_dict = {
        'Process': process_go,
        'Component': component_go,
        'Function': function_go
    }

    return go_terms_type_dict

def simple_random_sampling(
        cur_entity: Tuple[int, int],
        num_neg_sample: int,
        true_triplet: Dict,
        num_entity: int = None,
        go_terms: List = None,
        **kwargs
) -> List:
    """
    A simple strategy of negative sampling.

    Args:
        cur_entity: Fixed entity (id) with relation (id) which used to construct negative triplet samples with another entity
                    sampled from a specific entity set.
        true_triplet: postive triplet list.
        num_neg_sample: the number of negative sampling.
        num_entity: the size of sampling set. If the type of fixed entity is `Go`, the parameter could be ignored.
        go_terms: Go terms list are splited into three subsets based on ontology type. If the type of fixed entity is `Protein`,
                  the Go entity need to be sampled from a Go terms subset of corresponding ontology type.
    """


    is_go = False if go_terms is None else True

    negative_sample_list = []
    negative_sample_size = 0

    while negative_sample_size < num_neg_sample:
        if not is_go:
            negative_sample = np.random.randint(num_entity, size=num_neg_sample)
        else:
            negative_sample = np.random.choice(go_terms, size=num_neg_sample, replace=False)

        mask = np.in1d(
            negative_sample,
            true_triplet[cur_entity],
            assume_unique=True,
            invert=True
        )
        negative_sample = negative_sample[mask]
        negative_sample_list.append(negative_sample)
        negative_sample_size += negative_sample.size

    negative_sample = np.concatenate(negative_sample_list)[:num_neg_sample]
    return negative_sample

def get_triplet_data(data_path):
    heads = []
    relations = []
    tails = []
    true_tail = {}
    true_head = {}

    for line in open(data_path, 'r'):
        head, relation, tail = [int(id) for id in line.rstrip('\n').split()]
        heads.append(head)
        relations.append(relation)
        tails.append(tail)

        if (head, relation) not in true_tail:
            true_tail[(head, relation)] = []
        true_tail[(head, relation)].append(tail)
        if (relation, tail) not in true_head:
            true_head[(relation, tail)] = []
        true_head[(relation, tail)].append(head)

    true_tail = {key: np.array(list(set(val))) for key, val in true_tail.items()}
    true_head = {key: np.array(list(set(val))) for key, val in true_head.items()}
    return heads, relations, tails, true_tail, true_head
def get_fp(smiles):
    mol = Chem.MolFromSmiles(smiles)
    fp_numpy = np.zeros((0,), np.int8)  # Generate target pointer to fill
    if mol is None:
        return None
    fingerprints_vect = rdFingerprintGenerator.GetCountFPs(
        [mol], fpType=rdFingerprintGenerator.MorganFP
    )[0]
    DataStructs.ConvertToNumpyArray(fingerprints_vect, fp_numpy)
    return fp_numpy

class PairGODataset(UnicoreDataset):
    def __init__(self, args, pocket_dataset, mol_dataset, labels, split, use_cache=True, cache_dir=None):
        self.args = args
        self.pocket_dataset = pocket_dataset
        self.mol_dataset = mol_dataset
        self.labels = labels

        # use the cached file, or it will take loooooong time to load
        if use_cache:
            pocket_name2idx_file = f"{cache_dir}/data_json/cache/pocket_name2idx_train_blend.json"
            if os.path.exists(pocket_name2idx_file):
                self.pocket_name2idx = json.load(open(pocket_name2idx_file))
            else:
                self.pocket_name2idx = {x["pocket_name"]:i for i,x in enumerate(self.pocket_dataset)}
                json.dump(self.pocket_name2idx, open(pocket_name2idx_file, "w"))
        else:
            self.pocket_name2idx = {x["pocket_name"]: i for i, x in enumerate(self.pocket_dataset)}

        if use_cache:
            mol_smi2idx_file = f"{cache_dir}/data_json/cache/mol_smi2idx_train_blend.json"
            if os.path.exists(mol_smi2idx_file):
                self.mol_smi2idx = json.load(open(mol_smi2idx_file))
            else:
                self.mol_smi2idx = {x["smi_name"]: i for i, x in enumerate(self.mol_dataset)}
                json.dump(self.mol_smi2idx, open(mol_smi2idx_file, "w"))
        else:
            self.mol_smi2idx = {x["smi_name"]: i for i, x in enumerate(self.mol_dataset)}

        uniprot_ids = [x["uniprot"] for x in labels]
        self.uniprot_id_dict = {x:i for i,x in enumerate(set(uniprot_ids))}
        self.split = split
        if self.split == "train":
            self.max_lignum = args.max_lignum # default=16
        else:
            self.max_lignum = args.test_max_lignum # default 512

        if self.split == "train":
            trainidxmap = []
            for idx, assay_item in enumerate(self.labels):
                lig_info = assay_item["ligands"]
                trainidxmap += [idx]*math.ceil(len(lig_info)/max(self.max_lignum, 32))
            self.trainidxmap = trainidxmap

        self.epoch = 0

        self.go_types = {idx: line.rstrip('\n') for idx, line in
                         enumerate(open(os.path.join(self.args.data,'data_json/go_type_new.txt'), 'r'))}
        self.negative_sampling_fn = simple_random_sampling
        self.go_descs = {idx: line.rstrip('\n') for idx, line in
                         enumerate(open(os.path.join(self.args.data,'data_json/go_def_new.txt'), 'r'))}
        self.protein_tokenizer = AutoTokenizer.from_pretrained("esm2_t33_650M_UR50D", local_files_only=True)
        self.text_tokenizer = AutoTokenizer.from_pretrained('BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext', local_files_only=True)
        self.protein_seq = [line.rstrip('\n') for line in open(os.path.join(self.args.data,'data_json/protein_seq_new.txt'), 'r')]
        self.sample_tail = True
        self.sample_head = False
        self.go_terms_type_dict = _split_go_by_type(self.go_types)
        self.go_heads_gg, self.gg_relations_gg, self.go_tails_gg, self.true_tail_gg, self.true_head_gg = get_triplet_data(
            data_path=os.path.join(os.path.join(self.args.data,'data_json/go_go_triplet.txt'))
        )
        self.protein_heads, self.pg_relations, self.go_tails, self.true_tail, self.true_head = get_triplet_data(
            data_path=os.path.join(os.path.join(self.args.data,'data_json/merged_go_triplets.txt'))
        )

        self.num_neg_sample = 3
        self.num_proteins = len(self.protein_seq)
        self.max_text_seq_length = 128
        self.uniprot2pocket = json.load(open(os.path.join(self.args.data,'data_json/uniprot2pocket.json')))
        self.protein_combinded_seq = [line.rstrip('\n') for line in
                            open(os.path.join(self.args.data,'data_json/pocket_name2idx_train_blend_combined_seqs.txt'), 'r')]





    def __len__(self):
        if self.split == "train":
            import os
            world_size = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1
            div = self.args.batch_size * world_size
            return (len(self.trainidxmap) // div) * div
        else:
            return len(self.labels)

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.pocket_dataset.set_epoch(epoch)
        self.mol_dataset.set_epoch(epoch)
        super().set_epoch(epoch)

    def collater(self, samples):
        if self.split == "train":
            ret_pocket = []
            ret_lig = []
            batch_list = []
            act_list = []
            uniprot_list = []
            ret_protein = []
            assay_id_list = []
            pos_protein_input_ids_list = []
            pos_relation_ids_list = []
            pos_go_input_ids_list = []

            neg_protein_input_ids_list = []
            neg_relation_ids_list = []
            neg_go_input_ids_list = []
            pos_go_head_input_ids_gg_list = []
            pos_relation_ids_gg_list = []
            pos_go_tail_input_ids_gg_list = []
            neg_go_head_input_ids_gg_list = []
            neg_relation_ids_gg_list = []
            neg_go_tail_input_ids_gg_list = []

            protein_pos_num_list = []
            protein_neg_num_list = []

            saprot_list = []

            def pad_and_mask(batch_list):
                # 过滤掉空 list，同时转成 Tensor
                flat = [torch.tensor(x, dtype=torch.long) for x in batch_list if len(x) > 0]

                if len(flat) == 0:
                    # 返回形状为 (0, 1) 的空张量
                    return torch.empty((0, 1), dtype=torch.long), torch.empty((0, 1), dtype=torch.long)

                # padding 到右边，batch 在第一个维度
                padded = pad_sequence(flat, batch_first=True, padding_value=0)

                # attention_mask 中 1 表示有效 token，0 表示 pad
                attention_mask = (padded != 0).long()

                return padded, attention_mask

            if len(samples) == 0:
                return {}
            for pocket, ligs, acts, uniprot, assay_id, prot_seq ,batch_postive_protein_input_ids,batch_postive_relation_ids,batch_postive_go_input_ids,batch_negative_protein_input_ids,batch_negative_relation_ids,batch_negative_go_input_ids, batch_postive_go_head_input_ids_gg, batch_postive_relation_ids_gg, batch_postive_go_tail_input_ids_gg, batch_negative_go_head_input_ids_gg, batch_negative_relation_ids_gg, batch_negative_go_tail_input_ids_gg, batch_protein_pos_num,batch_protein_neg_num,batch_negative_pocket_input_ids_list, batch_saprot_list in samples:
                ret_pocket.append(pocket)
                lignum_old = len(ret_lig)
                ret_lig += ligs
                batch_list.append([lignum_old, len(ret_lig)])
                uniprot_list.append(self.uniprot_id_dict[uniprot])
                assay_id_list.append(assay_id)
                act_list.append(acts)
                ret_protein.append(prot_seq)
                saprot_list.append(batch_saprot_list)
                pos_protein_input_ids_list += batch_postive_protein_input_ids
                pos_relation_ids_list += batch_postive_relation_ids
                pos_go_input_ids_list += batch_postive_go_input_ids

                neg_protein_input_ids_list += batch_negative_protein_input_ids
                neg_relation_ids_list += batch_negative_relation_ids
                neg_go_input_ids_list += batch_negative_go_input_ids

                pos_go_head_input_ids_gg_list += batch_postive_go_head_input_ids_gg
                pos_relation_ids_gg_list += batch_postive_relation_ids_gg
                pos_go_tail_input_ids_gg_list += batch_postive_go_tail_input_ids_gg

                neg_go_head_input_ids_gg_list += batch_negative_go_head_input_ids_gg
                neg_relation_ids_gg_list += batch_negative_relation_ids_gg
                neg_go_tail_input_ids_gg_list += batch_negative_go_tail_input_ids_gg

                protein_pos_num_list +=batch_protein_pos_num
                protein_neg_num_list +=batch_protein_neg_num

            pos_protein_input_ids, pos_protein_mask = pad_and_mask(pos_protein_input_ids_list)
            pos_go_input_ids, pos_go_mask = pad_and_mask(pos_go_input_ids_list)
            pos_relation_ids = torch.tensor(pos_relation_ids_list, dtype=torch.long)

            neg_protein_input_ids, neg_protein_mask = pad_and_mask(neg_protein_input_ids_list)
            neg_go_input_ids, neg_go_mask = pad_and_mask(neg_go_input_ids_list)
            neg_relation_ids = torch.tensor(neg_relation_ids_list, dtype=torch.long)

            pos_go_head_input_ids_gg, pos_go_head_mask_gg = pad_and_mask(pos_go_head_input_ids_gg_list)
            pos_go_tail_input_ids_gg, pos_go_tail_mask_gg = pad_and_mask(pos_go_tail_input_ids_gg_list)
            pos_relation_ids_gg = torch.tensor(pos_relation_ids_gg_list, dtype=torch.long)

            neg_go_head_input_ids_gg, neg_go_head_mask_gg = pad_and_mask(neg_go_head_input_ids_gg_list)
            neg_go_tail_input_ids_gg, neg_go_tail_mask_gg = pad_and_mask(neg_go_tail_input_ids_gg_list)
            neg_relation_ids_gg = torch.tensor(neg_relation_ids_gg_list, dtype=torch.long)



            protein_pos_num = torch.tensor(protein_pos_num_list, dtype=torch.long)
            protein_neg_num = torch.tensor(protein_neg_num_list, dtype=torch.long)





            ret_pocket = self.pocket_dataset.collater(ret_pocket)
            ret_lig = self.mol_dataset.collater(ret_lig)
            negative_pocket = self.pocket_dataset.collater(batch_negative_pocket_input_ids_list)





            return {"pocket": ret_pocket, "lig": ret_lig, "protein": ret_protein,
                    "batch_list": batch_list, "act_list": act_list,
                    "uniprot_list": uniprot_list, "assay_id_list": assay_id_list,"protein_go":{
                'pos_protein_input_ids': pos_protein_input_ids,
                'pos_protein_attention_mask': pos_protein_mask,
                'pos_relation_ids': pos_relation_ids,
                'pos_go_input_ids': pos_go_input_ids,
                'pos_go_attention_mask': pos_go_mask,

                'neg_protein_input_ids': neg_protein_input_ids,
                'neg_protein_attention_mask': neg_protein_mask,
                'neg_relation_ids': neg_relation_ids,
                'neg_go_input_ids': neg_go_input_ids,
                'neg_go_attention_mask': neg_go_mask,
                'protein_pos_num': protein_pos_num,
                'protein_neg_num': protein_neg_num,
                'negative_pocket_input_ids_list' :negative_pocket,
                'saprot_list':saprot_list
            },"go_go":{

                'pos_go_head_input_ids_gg': pos_go_head_input_ids_gg,
                'pos_go_head_attention_mask_gg': pos_go_head_mask_gg,
                'pos_relation_ids_gg': pos_relation_ids_gg,
                'pos_go_tail_input_ids_gg': pos_go_tail_input_ids_gg,
                'pos_go_tail_attention_mask_gg': pos_go_tail_mask_gg,

                'neg_go_head_input_ids_gg': neg_go_head_input_ids_gg,
                'neg_go_head_attention_mask_gg': neg_go_head_mask_gg,
                'neg_relation_ids_gg': neg_relation_ids_gg,
                'neg_go_tail_input_ids_gg': neg_go_tail_input_ids_gg,
                'neg_go_tail_attention_mask_gg': neg_go_tail_mask_gg}}
        else:
            ret_pocket = []
            ret_lig = []
            batch_list = []
            act_list = []
            uniprot_list = []
            ret_protein = []
            assay_id_list = []
            saprot_list = []

            if len(samples) == 0:
                return {}
            for pocket, ligs, acts, uniprot, assay_id, prot_seq,saprot in samples:
                ret_pocket.append(pocket)
                lignum_old = len(ret_lig)
                ret_lig += ligs
                batch_list.append([lignum_old, len(ret_lig)])
                uniprot_list.append(self.uniprot_id_dict[uniprot])
                assay_id_list.append(assay_id)
                act_list.append(acts)
                ret_protein.append(prot_seq)
                saprot_list.append(saprot)


            ret_pocket = self.pocket_dataset.collater(ret_pocket)
            ret_lig = self.mol_dataset.collater(ret_lig)
            return {"pocket": ret_pocket, "lig": ret_lig, "protein": ret_protein,
                    "batch_list": batch_list, "act_list": act_list,
                    "uniprot_list": uniprot_list, "assay_id_list": assay_id_list,'protein_go':{'saprot_list':saprot_list}}

    # @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        if self.split == "train":
            t_idx = self.trainidxmap[idx]
        else:
            t_idx = idx

        with data_utils.numpy_seed(1111, idx, self.epoch):
            pocket_name = np.random.choice(self.labels[t_idx]["pockets"], 1, replace=False)[0]

        lig_info = self.labels[t_idx]["ligands"]
        lig_info = [x for x in lig_info if x["smi"] in self.mol_smi2idx]
        uniprot = self.labels[t_idx]["uniprot"]
        assay_id = self.labels[t_idx].get("assay_id", "none")
        prot_seq = self.labels[t_idx]["sequence"]
        if len(lig_info) > self.max_lignum:
            with data_utils.numpy_seed(1111, idx, self.epoch):
                lig_idxes = np.random.choice(list(range(len(lig_info))), self.max_lignum, replace=False)
                lig_idxes = sorted(lig_idxes)
                lig_info = [lig_info[idx] for idx in lig_idxes]

        lig_idxes = [self.mol_smi2idx[info["smi"]] for info in lig_info]
        pocket_idx = self.pocket_name2idx[pocket_name]
        lig_act = [info["act"] for info in lig_info]
        pocket_data = self.pocket_dataset[pocket_idx]
        lig_data = [self.mol_dataset[x] for x in lig_idxes]
        saprot_data = self.labels[t_idx]["sa_seq"]
        if isinstance(saprot_data, list) and len(saprot_data) == 1 and isinstance(saprot_data[0], str):
        # 如果 sa_prot 是形如 ["xxx"] 的列表，转换为字符串
            saprot_data= saprot_data[0]

        if self.split == "train":
            postive_protein_input_ids = []
            postive_relation_ids = []
            postive_go_input_ids = []

            negative_protein_input_ids_list = []
            negative_relation_ids_list = []
            negative_go_input_ids_list = []
            negative_pocket_input_ids_list = []

            protein_neg_num = []
            protein_pos_num = []

            if 'go_triplets' in self.labels[t_idx].keys():
                go_triplets = self.labels[t_idx]['go_triplets']
                sampled_go_triplets = random.sample(go_triplets, k=min(5, len(go_triplets)))
                if len(sampled_go_triplets) < 5 and len(sampled_go_triplets) !=0:
                   last = sampled_go_triplets[-1]
                   sampled_go_triplets += [last] * (5 - len(sampled_go_triplets))
                protein_pos_num = [len(sampled_go_triplets)]
                # if len(sampled_go_triplets) ==0:
                #     protein_neg_num = [0]
                neg_num =0



                for i in sampled_go_triplets:
                    protein_head_id, relation_id, go_tail_id = i
                    go_tail_type = self.go_types[go_tail_id]
                    go_desc = self.go_descs[go_tail_id]
                    go_input_ids = self.text_tokenizer.encode(go_desc, max_length=128, truncation=True, padding='max_length')
                    assert set(self.labels[t_idx]['sequence'])& set(self.protein_seq[protein_head_id])
                    # protein_input_ids = self.protein_tokenizer.encode(self.labels[t_idx]['sequence'])
                    # postive_protein_input_ids.append(protein_input_ids)
                    postive_relation_ids.append(relation_id)
                    postive_go_input_ids.append(go_input_ids)



                    if self.sample_tail:
                        tail_negative_samples = self.negative_sampling_fn(
                            cur_entity=(protein_head_id, relation_id),
                            num_neg_sample=self.num_neg_sample,
                            true_triplet=self.true_tail,
                            num_entity=None,
                            go_terms=self.go_terms_type_dict[go_tail_type]
                        )

                        for neg_go_id in tail_negative_samples:
                            neg_go_desc = self.go_descs[neg_go_id]
                            neg_go_input_ids = self.text_tokenizer.encode(neg_go_desc, max_length=self.max_text_seq_length,
                                                                          truncation=True, padding='max_length')
                            random_pocket = random.choice(self.uniprot2pocket[uniprot])
                            pocket_data = self.pocket_dataset[self.pocket_name2idx[random_pocket]]
                            negative_pocket_input_ids_list.append(pocket_data)
                            # negative_protein_input_ids_list.append(protein_input_ids)
                            negative_relation_ids_list.append(relation_id)
                            negative_go_input_ids_list.append(neg_go_input_ids)
                        neg_num += len(tail_negative_samples)
                        


                    if self.sample_head:
                        head_negative_samples = self.negative_sampling_fn(
                            cur_entity=(relation_id, go_tail_id),
                            num_neg_sample=self.num_neg_sample,
                            true_triplet=self.true_head,
                            num_entity=self.num_proteins,
                            go_terms=None,
                        )

                        for neg_protein_id in head_negative_samples:
                            neg_protein_seq = list(self.protein_seq[neg_protein_id])
                            neg_protein_input_ids = self.protein_tokenizer.encode(neg_protein_seq)


                            negative_protein_input_ids_list.append(neg_protein_input_ids)
                            negative_relation_ids_list.append(relation_id)
                            negative_go_input_ids_list.append(go_input_ids)
                protein_neg_num.append(neg_num)
            else:
                print()




            postive_go_head_input_ids_gg = []
            postive_relation_ids_gg = []
            postive_go_tail_input_ids_gg = []
            negative_go_head_input_ids_gg = []
            negative_relation_ids_gg = []
            negative_go_tail_input_ids_gg = []
            for j in self.labels[t_idx]['go_go_triples']:
                go_head_id, relation_id, go_tail_id = map(int, j.strip().split())

                go_head_type = self.go_types[go_head_id]
                go_tail_type = self.go_types[go_tail_id]

                go_head_desc = self.go_descs[go_head_id]
                go_tail_desc = self.go_descs[go_tail_id]
                go_head_input_ids = self.text_tokenizer.encode(go_head_desc, padding='max_length', truncation=True,
                                                               max_length=self.max_text_seq_length)
                go_tail_input_ids = self.text_tokenizer.encode(go_tail_desc, padding='max_length', truncation=True,
                                                               max_length=self.max_text_seq_length)
                postive_go_head_input_ids_gg.append(go_head_input_ids)
                postive_relation_ids_gg.append(relation_id)
                postive_go_tail_input_ids_gg.append(go_tail_input_ids)



                if self.sample_tail:
                    tail_negative_samples = self.negative_sampling_fn(
                        cur_entity=(go_head_id, relation_id),
                        num_neg_sample=self.num_neg_sample,
                        true_triplet=self.true_tail_gg,
                        num_entity=None,
                        go_terms=self.go_terms_type_dict[go_tail_type]
                    )

                    for neg_go_id in tail_negative_samples:
                        neg_go_desc = self.go_descs[neg_go_id]
                        neg_go_input_ids = self.text_tokenizer.encode(neg_go_desc, max_length=self.max_text_seq_length,
                                                                      truncation=True, padding='max_length')

                        negative_go_head_input_ids_gg.append(go_head_input_ids)
                        negative_relation_ids_gg.append(relation_id)
                        negative_go_tail_input_ids_gg.append(neg_go_input_ids)

                if self.sample_head:
                    head_negative_samples = self.negative_sampling_fn(
                        cur_entity=(relation_id, go_tail_id),
                        num_neg_sample=self.num_neg_sample,
                        true_triplet=self.true_head_gg,
                        num_entity=None,
                        go_terms=self.go_terms_type_dict[go_head_type]
                    )

                    for neg_go_id in head_negative_samples:
                        neg_go_desc = self.go_descs[neg_go_id]
                        neg_go_input_ids = self.text_tokenizer.encode(neg_go_desc, max_length=self.max_text_seq_length,
                                                                      truncation=True, padding='max_length')

                        negative_go_head_input_ids_gg.append(neg_go_input_ids)
                        negative_relation_ids_gg.append(relation_id)
                        negative_go_tail_input_ids_gg.append(go_tail_input_ids)


            return pocket_data, lig_data, lig_act, uniprot, assay_id, prot_seq, postive_protein_input_ids, postive_relation_ids, postive_go_input_ids, negative_protein_input_ids_list, negative_relation_ids_list, negative_go_input_ids_list, postive_go_head_input_ids_gg, postive_relation_ids_gg, postive_go_tail_input_ids_gg, negative_go_head_input_ids_gg, negative_relation_ids_gg, negative_go_tail_input_ids_gg,protein_pos_num,protein_neg_num,negative_pocket_input_ids_list,saprot_data
        else:
            return pocket_data, lig_data, lig_act, uniprot, assay_id, prot_seq,saprot_data