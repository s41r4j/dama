"""DAMA T1 (2026-12-05): relative-day tags in the packet (arm ua1500_t1), LongMemEval-S dev. Built from
../dama_causal_2026-12-04/k_c1 (C1 kernel). Rules: README.md next to this file.

Earlier docstring: DAMA C1/R2 (2026-12-04): causal evidence test and second reader on LongMemEval-S dev. Copy of
../dama_fuse_2026-12-03/dama_fuse_lme.py with arms gold1500 (DAMA packet with every gold evidence line the selector
reads forced in) and drop1500 (all gold lines forced out), and CONFIG["reader"]. Rules: README.md next to this file.

Earlier docstring: DAMA sprint F1 (2026-12-03): fused selector on LongMemEval-S dev. Copy of ../dama_sealed_2026-12-03/dama_sealed_lme.py
with arm fuse1500 (synth_ua and the untrained reranker, 50/50 mean of within-question percentile ranks over the lines the
selector reads) and reading arms ua1500, fuse1500, ce0_1500 only (no rag). Dev only. Rules: README.md next to this file.

Original docstring: DAMA sealed run, LongMemEval-S (docs/ROADMAP.md Phase 1-2; built 2026-12-03 from ../dama_lmem_2026-11-29/dama_lmem.py).

split "holdout": the 282 sealed holdout questions (only with CONFIG["unseal"] == SEAL_KEY, set by the sealed kernel after
the freeze tag). split "dev": the dress rehearsal, N_DEV fixed dev questions, with packet parity against e2e run 3.
Arms (reading order): ua1500 (DamaMemory + synth_ua, the shipped model), rrf1500 (same pool, no selector), rag1500
(Qwen3-Embedding-0.6B over every turn), dense1500 (bge-small over every turn: the index's own vectors), ce0_1500 (the
untrained base reranker in the selector's place, pointwise, same read cap). Reader Qwen3.5-9B (P4, assistant style,
thinking off, temperature 0), judges Qwen2.5-7B + Llama-3.1-8B. Rule R for repeated sessions. Each arm reads its
questions in one fixed shuffled order (seed 13) with a time check, so an arm cut by time reads a random subset.
Local dry run (no /kaggle): DAMA_LMEM_S path, DAMA_LMEM_N questions, CPU, no reader or judges.
"""
import glob
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

CONFIG = {"split": "dev", "n_dev": 218, "unseal": "", "limit_h": 8.0, "rag_stop_h": 4.0, "reader_by_h": 6.4,
          "reader": "Qwen/Qwen3.5-9B", "reader_len": 40960, "arms": "ua1500,ua1500_t1",
          "rag_id": "Qwen/Qwen3-Embedding-0.6B", "ce_id": "Alibaba-NLP/gte-reranker-modernbert-base"}
SEAL_KEY = "dama-v1-freeze"
_OVR = os.environ.get("DAMA_LMEM_CONFIG") or r'''__CONFIG__'''
CONFIG.update(json.loads(_OVR) if _OVR.startswith("{") else {})
# dev rehearsal only: {qid: {arm: sha256(packet text)[:16]}} of e2e run 3's packets (ua1500, rrf1500, rag1500); {} for holdout
_EXP = os.environ.get("DAMA_LMEM_EXPECT")
EXPECT = json.loads(Path(_EXP).read_text()) if _EXP else (lambda t: {} if t.startswith("__") else json.loads(t))(r'''{"1e043500": {"ua1500": "bf2d39e01f4b2787", "rrf1500": "cdf34b7589501cf1", "rag1500": "b4cdcaf823f3704c"}, "f8c5f88b": {"ua1500": "e2d36f1db7b063b9", "rrf1500": "46ad101c4880b015", "rag1500": "0fcbbfb143592dce"}, "5d3d2817": {"ua1500": "0c6f8c239a68997f", "rrf1500": "8d152cecf9a1ef4c", "rag1500": "2ec39ad32e39d012"}, "3b6f954b": {"ua1500": "8f89e4d07329cd38", "rrf1500": "763099b8b733feb5", "rag1500": "73d5bf253e8bd985"}, "66f24dbb": {"ua1500": "6abe00124b5e8ce9", "rrf1500": "c9a6391994c0e88e", "rag1500": "423a31147e740629"}, "21436231": {"ua1500": "b6fb1b2bd1349629", "rrf1500": "3d05bb3716e4fcc6", "rag1500": "1653a48e51837879"}, "0862e8bf": {"ua1500": "57e17d0d4eeabe03", "rrf1500": "71760703b9619af6", "rag1500": "8a8c1793859b35b7"}, "853b0a1d": {"ua1500": "5f60f29b7ce745cd", "rrf1500": "c0d3e367180d5ac4", "rag1500": "aba5377a9f7e1b21"}, "a06e4cfe": {"ua1500": "167a8ae168180179", "rrf1500": "8a8066f0d1e30007", "rag1500": "04dd8166dd4b0251"}, "25e5aa4f": {"ua1500": "3b01afbaaa88b33e", "rrf1500": "c9d1a9ba09fa0e51", "rag1500": "4ee628e9690ced61"}, "86b68151": {"ua1500": "01e6a1f49e5385a2", "rrf1500": "e34eacc58a6c5b83", "rag1500": "8ac2d7cb737950a5"}, "ccb36322": {"ua1500": "e693a43d9d9026f8", "rrf1500": "90a0bc701abf17c7", "rag1500": "55bb3fb4f08293ac"}, "b320f3f8": {"ua1500": "abda53f2bd44932f", "rrf1500": "942447b4c82198ce", "rag1500": "4babdb10590c3288"}, "4fd1909e": {"ua1500": "b3c4f7be6b7b23f2", "rrf1500": "6f0f81b8fa4d113c", "rag1500": "15aecfd85114a7dc"}, "8e9d538c": {"ua1500": "342e1436d6b90ce1", "rrf1500": "be961a1d809f2b4d", "rag1500": "e481a564646b0fa3"}, "4100d0a0": {"ua1500": "9d08f577f650d65e", "rrf1500": "0e43e8a903c5cacd", "rag1500": "a27af424d9f7fac9"}, "faba32e5": {"ua1500": "2086ecb96145b50d", "rrf1500": "cefed701104f07e8", "rag1500": "47d18543ca8da1b2"}, "c14c00dd": {"ua1500": "33056c5f84c39dcf", "rrf1500": "b81b871eaceb4c03", "rag1500": "51d9c0599458e3ab"}, "bc8a6e93_abs": {"ua1500": "6bc8010820dd91e2", "rrf1500": "22a6402a455202cd", "rag1500": "a63c26a839981126"}, "29f2956b_abs": {"ua1500": "390f4e0f68b28c23", "rrf1500": "e8189d84721411d7", "rag1500": "a06c27b0c05d1068"}, "0a995998": {"ua1500": "7b2d8fe6c3f4c108", "rrf1500": "a296620e6c65da48", "rag1500": "8fe58c138c2f8a15"}, "dd2973ad": {"ua1500": "f1e7d9fddf7ad0ab", "rrf1500": "eb523d6c19a7284b", "rag1500": "1651ce65aeaf45bd"}, "c4a1ceb8": {"ua1500": "b3eca80ba133722d", "rrf1500": "3505f1f630070f2b", "rag1500": "3652c60173b975ea"}, "gpt4_a56e767c": {"ua1500": "1514e34174fa5f36", "rrf1500": "629e307cec839202", "rag1500": "9eb508c1e0ec407e"}, "60bf93ed": {"ua1500": "44de7c4141c8a38c", "rrf1500": "18f477386cf35ae6", "rag1500": "27f0197ae56e831a"}, "9d25d4e0": {"ua1500": "9532c8e46b33b2bd", "rrf1500": "28d495bb8c500bce", "rag1500": "b421399a91aeef18"}, "a9f6b44c": {"ua1500": "01236bee8dd01648", "rrf1500": "cd2cd5d41a64bfc4", "rag1500": "4c95695ef259f1a9"}, "c2ac3c61": {"ua1500": "c3fca2308800538d", "rrf1500": "88cd8354c9fe2842", "rag1500": "65a8716853c4e190"}, "gpt4_2f91af09": {"ua1500": "cc8f3bb30a7bb5d3", "rrf1500": "a923ef40670a3122", "rag1500": "937590a0178b5ccf"}, "80ec1f4f_abs": {"ua1500": "47ce164faa7bbbd6", "rrf1500": "a20dfaa8ea89ee71", "rag1500": "678d17774b6128c3"}, "edced276_abs": {"ua1500": "5da6d81a8669a445", "rrf1500": "0f1a22ca71f4730f", "rag1500": "04e1a2168c2bcb9e"}, "8a2466db": {"ua1500": "f490b753017c9c84", "rrf1500": "3b4e10d882822a97", "rag1500": "43a420d58f3dd98e"}, "06878be2": {"ua1500": "e473cca9a48521c7", "rrf1500": "7b89711d34eac274", "rag1500": "2c2f6ad06d5cdfba"}, "75832dbd": {"ua1500": "1021044dab2afba0", "rrf1500": "1ea32e3219427f3f", "rag1500": "fb46447a482d38b7"}, "0edc2aef": {"ua1500": "aa5d753173c64b49", "rrf1500": "e18ef1f54e437d3c", "rag1500": "59400cabf85df170"}, "35a27287": {"ua1500": "574563a02da6b644", "rrf1500": "64291db223bb4c01", "rag1500": "fd14b4cd8430ee8c"}, "32260d93": {"ua1500": "2c8b28972596727f", "rrf1500": "e34300df11031880", "rag1500": "50097207131568a9"}, "afdc33df": {"ua1500": "2f8e895e3fa03cb7", "rrf1500": "923c0b6e24ea57f4", "rag1500": "9e6a17bf34b6c91c"}, "caf03d32": {"ua1500": "5f15fb937d6e7337", "rrf1500": "590efefdd5a382a7", "rag1500": "d338cf70b8cecf62"}, "54026fce": {"ua1500": "c611ad86c613709f", "rrf1500": "490e7885e5341421", "rag1500": "e0096be38d2c58b7"}, "6b7dfb22": {"ua1500": "282f509c534cd0e9", "rrf1500": "74f7b3aa1c52cd50", "rag1500": "8459801485efa3ab"}, "09d032c9": {"ua1500": "3d89b1bbf74d9651", "rrf1500": "899c3e5aa8a41d13", "rag1500": "6e7cbefb056c55a2"}, "d24813b1": {"ua1500": "3448e0f45d680150", "rrf1500": "0f2d42abd37d93c2", "rag1500": "d77062bac48e0546"}, "57f827a0": {"ua1500": "458434e326260e4c", "rrf1500": "b6c2b8f3b52925af", "rag1500": "81738d33a3b1a21b"}, "505af2f5": {"ua1500": "d3588565a87e102f", "rrf1500": "870ad7b8f50e5f72", "rag1500": "42dbd437eb99f04b"}, "75f70248": {"ua1500": "881a36fafca5a4b8", "rrf1500": "4a2c81c19a4d4e91", "rag1500": "8a5b1b3a249f86a9"}, "d6233ab6": {"ua1500": "77118781410a133e", "rrf1500": "37c7d39809b722a4", "rag1500": "8ca5f5fdc9fd0741"}, "a89d7624": {"ua1500": "261a9e32c50bab9c", "rrf1500": "65abe3154a12c0e5", "rag1500": "30734aca094ae63a"}, "1d4e3b97": {"ua1500": "9dad06660e8846a1", "rrf1500": "a6724c96d68229ff", "rag1500": "efc923133ea349b1"}, "1c0ddc50": {"ua1500": "4f468cb089f2f8b4", "rrf1500": "9897c388e22acd61", "rag1500": "d030c5f949484225"}, "0a34ad58": {"ua1500": "d1fdf1ef9d68364f", "rrf1500": "048a6693b50aa193", "rag1500": "5b4076dc519cabe6"}, "cc06de0d": {"ua1500": "23f6426ac0e465f4", "rrf1500": "4505d6bc7b0ab894", "rag1500": "4505d6bc7b0ab894"}, "3fdac837": {"ua1500": "ee0daa94c4348681", "rrf1500": "1a1688674e669705", "rag1500": "53766c07670bd8e6"}, "27016adc": {"ua1500": "4d484c506f9d99af", "rrf1500": "bad0da1f64266f78", "rag1500": "12a08fcfe8573eea"}, "77eafa52": {"ua1500": "1714bef3c8eb375c", "rrf1500": "685b69b7e05eb39b", "rag1500": "2a760dbeec995baa"}, "92a0aa75": {"ua1500": "113f71785ec33621", "rrf1500": "1852a4b6d2710c46", "rag1500": "e9c4b1dd326aa682"}, "60159905": {"ua1500": "c92ce9cd77e67344", "rrf1500": "c15c6cb720d648c0", "rag1500": "7dbeaecc6ef0bf41"}, "bc149d6b": {"ua1500": "9120e6dab3d541f9", "rrf1500": "aa648903cdee68df", "rag1500": "4b43155e857a672f"}, "c18a7dc8": {"ua1500": "2716e9965c407b57", "rrf1500": "246837e61ac15750", "rag1500": "cff5efbcb043c221"}, "2311e44b_abs": {"ua1500": "6a040f862db4b251", "rrf1500": "74b0fa80914fb74b", "rag1500": "1f3965348a4b0991"}, "gpt4_59149c77": {"ua1500": "2d4f7a9d9e6c9054", "rrf1500": "f20818237d1465d0", "rag1500": "dd9ae12b607ea91f"}, "gpt4_fa19884c": {"ua1500": "9fa78ef0267e44d1", "rrf1500": "2ae567af25157791", "rag1500": "69c9b89b982b5c99"}, "0bc8ad92": {"ua1500": "20be37e9ae7bccac", "rrf1500": "90bfe818d154b43d", "rag1500": "dcded56784a43783"}, "af082822": {"ua1500": "61a7b784f6031bc2", "rrf1500": "0ac2b84ca39079b7", "rag1500": "f80ff48c243a9c44"}, "gpt4_4929293a": {"ua1500": "591605fa70bb284f", "rrf1500": "d915cb7db1219f94", "rag1500": "5fb0f0a88cea10ed"}, "gpt4_b5700ca9": {"ua1500": "c6dc37d9776489d5", "rrf1500": "61f645ea170e4ddf", "rag1500": "9ee4df5304b518fa"}, "gpt4_e072b769": {"ua1500": "d284287fe22f7d09", "rrf1500": "145f397f58c2d192", "rag1500": "c06dd9df451f8bc8"}, "0db4c65d": {"ua1500": "4c6ffd80850e0348", "rrf1500": "46e59d6284d5b03e", "rag1500": "c0276264a48385fa"}, "gpt4_7f6b06db": {"ua1500": "f7522998608ed5ff", "rrf1500": "1e91aa9a0cf11c0b", "rag1500": "97ce802561992c5c"}, "gpt4_8279ba02": {"ua1500": "821453a2d8552867", "rrf1500": "a1f13f7e8981262b", "rag1500": "df285335bb6cdfe5"}, "gpt4_18c2b244": {"ua1500": "e99eb30ef718404d", "rrf1500": "9010ab56dad44801", "rag1500": "f527407d87127ee8"}, "gpt4_a1b77f9c": {"ua1500": "6e3b4f5f0997f5d8", "rrf1500": "4639a6c228699da5", "rag1500": "36780970df5911e9"}, "gpt4_7a0daae1": {"ua1500": "b9d3dd6230ea44b3", "rrf1500": "ac7adf69827ccb1e", "rag1500": "d350bc0f3d48d1ab"}, "gpt4_4fc4f797": {"ua1500": "93dd8a58c462fe01", "rrf1500": "9c0ad4d524d570d6", "rag1500": "15ec31ee106e9174"}, "gpt4_61e13b3c": {"ua1500": "3889bc90fb4d3d0f", "rrf1500": "6b2af3e747178006", "rag1500": "2adea36dee646db1"}, "gpt4_45189cb4": {"ua1500": "0bfae5e5d9f0c9ae", "rrf1500": "1b3e268aaef39f40", "rag1500": "1797a9570a496e4e"}, "gpt4_8e165409": {"ua1500": "a60018a7ebe1946d", "rrf1500": "6078ea4e86a7bb51", "rag1500": "a65f90570127e6ac"}, "gpt4_74aed68e": {"ua1500": "36ae8a627f4e6ff2", "rrf1500": "6a13398b53e6de5f", "rag1500": "4ec0cea7e4ed1fc1"}, "bcbe585f": {"ua1500": "e0c8e839b4ce92e9", "rrf1500": "89ab726cec3f689f", "rag1500": "025326025a84392f"}, "gpt4_21adecb5": {"ua1500": "a2edf82e335ee5b6", "rrf1500": "041e939fc8220f92", "rag1500": "d18007260b037178"}, "gpt4_98f46fc6": {"ua1500": "0a4133823be93405", "rrf1500": "df9d69b519bd219f", "rag1500": "79af72df6ad84c0e"}, "eac54adc": {"ua1500": "4267bc6a66189f7b", "rrf1500": "c9855bcaa22008fb", "rag1500": "1bf90decd8e03615"}, "gpt4_a2d1d1f6": {"ua1500": "a73771343c4d87de", "rrf1500": "c952cd8e5d0795b9", "rag1500": "c875d0f3f4acd5b5"}, "gpt4_85da3956": {"ua1500": "2389653df3614df4", "rrf1500": "eec826924d9faf44", "rag1500": "b618270460a8b2f4"}, "gpt4_68e94287": {"ua1500": "a30b127a6338e152", "rrf1500": "34b0268ec34e9b14", "rag1500": "a0d411101080f098"}, "gpt4_e414231e": {"ua1500": "a6a317f7309e19e1", "rrf1500": "0f71ad861893932a", "rag1500": "27f30fcab6a216b0"}, "gpt4_e061b84g": {"ua1500": "d94e6c41f640157e", "rrf1500": "579421334bd5fc7f", "rag1500": "fdd95b309a32b318"}, "71017277": {"ua1500": "c58706aff7650dab", "rrf1500": "a962330bee589bbf", "rag1500": "23eb343418df8b3c"}, "b46e15ee": {"ua1500": "73f7c26092969b7b", "rrf1500": "ed6d1942555ac9c9", "rag1500": "3276d0b8e59f3283"}, "gpt4_d6585ce9": {"ua1500": "7bdd45ff350147af", "rrf1500": "4c51d76e309f0a77", "rag1500": "afea59435c52b136"}, "gpt4_1e4a8aec": {"ua1500": "00251c04d50e9245", "rrf1500": "dce53f5c07772297", "rag1500": "14394ea0d33e38fc"}, "gpt4_59149c78": {"ua1500": "54ffc90301fc9435", "rrf1500": "9a595f8c7e1d6c84", "rag1500": "b8718888c9d57a87"}, "gpt4_e414231f": {"ua1500": "e2c36ee7d4c82b5c", "rrf1500": "66d49640cdfa1c80", "rag1500": "3672e27d89abbf2f"}, "gpt4_4929293b": {"ua1500": "f7222fdad9188e08", "rrf1500": "58a630c38ec3e75f", "rag1500": "9a31e965a923495c"}, "4dfccbf8": {"ua1500": "af0e962c42dbf580", "rrf1500": "3261364af7671a1f", "rag1500": "be5c2741e53f4b38"}, "0bc8ad93": {"ua1500": "8fc86f807eaca0a8", "rrf1500": "126c038366939b15", "rag1500": "f1e75824755688aa"}, "gpt4_8279ba03": {"ua1500": "ecc8a1ed606509ad", "rrf1500": "2bf901b33f1d7bbf", "rag1500": "aecba58334bd1e79"}, "gpt4_2655b836": {"ua1500": "9451767167448b1c", "rrf1500": "d86cbd896f0bcff9", "rag1500": "e63f4ad33a4c958e"}, "gpt4_2487a7cb": {"ua1500": "c8ca72db57f0cd1a", "rrf1500": "bb8ec5cb34051cb3", "rag1500": "74508ea6b6bb8553"}, "gpt4_2312f94c": {"ua1500": "a76cdb55e868099c", "rrf1500": "ee3a94bc977b67be", "rag1500": "35d52e03ddbe58f8"}, "0bb5a684": {"ua1500": "1fb37f90365b31c1", "rrf1500": "fd5297cda6be5c53", "rag1500": "cf50c3eb8a9494e8"}, "gpt4_385a5000": {"ua1500": "9e71072b9d81308c", "rrf1500": "446f3c065abfe2b3", "rag1500": "63f6d7acc30333e1"}, "bbf86515": {"ua1500": "5f0f6bd067b855b1", "rrf1500": "1e2f52e4b4e29df5", "rag1500": "13d31deaa565b54f"}, "gpt4_5dcc0aab": {"ua1500": "12f6e46b2c297ce0", "rrf1500": "f7cec81e2fe8b2a1", "rag1500": "ae04dd3b067d4f31"}, "f0853d11": {"ua1500": "4af62cb990a76b72", "rrf1500": "56162ccd795e3407", "rag1500": "2c3470ec00e194ba"}, "gpt4_6ed717ea": {"ua1500": "1e1db7f85e9676c1", "rrf1500": "29f8faf9a8560382", "rag1500": "682fee2239674e36"}, "a3838d2b": {"ua1500": "68783963ebc0a998", "rrf1500": "551c56ec608e9f7e", "rag1500": "551c56ec608e9f7e"}, "gpt4_65aabe59": {"ua1500": "f46d90264e36cc4f", "rrf1500": "09706f4a0f1cda33", "rag1500": "8e0931267a825db3"}, "e4e14d04": {"ua1500": "0df3c1af65751aa1", "rrf1500": "785d77001fbd93d3", "rag1500": "b65378860e5bd196"}, "gpt4_2c50253f": {"ua1500": "4882a3a20a1a00c5", "rrf1500": "ddf0ac7357f9dd2c", "rag1500": "c6f14396c73a1597"}, "dcfa8644": {"ua1500": "5862de1e234835a0", "rrf1500": "b08d26cd677b240e", "rag1500": "459667d5d6c305f5"}, "gpt4_9a159967": {"ua1500": "f7756b9f4ea21ad6", "rrf1500": "05e3ecca9c1df8cd", "rag1500": "678a2948b1f0fdc9"}, "gpt4_d9af6064": {"ua1500": "3e4c9a7104b65d99", "rrf1500": "7f6973a76c5bfc58", "rag1500": "8e30fc005c15ffca"}, "993da5e2": {"ua1500": "3dd27ee96117333f", "rrf1500": "d27070bb5e1cd1c9", "rag1500": "658d602bd9c21e57"}, "a3045048": {"ua1500": "9d3988f5ba9221a7", "rrf1500": "f1cb217a71182e87", "rag1500": "aed9289d6173da22"}, "gpt4_d31cdae3": {"ua1500": "efbd2728f899edc7", "rrf1500": "5b80e7e0f7de95da", "rag1500": "3bc8a7006161621d"}, "b29f3365": {"ua1500": "15d99a8142bb8323", "rrf1500": "568ea7b87640931f", "rag1500": "0c6a432890a52afb"}, "gpt4_213fd887": {"ua1500": "0ee88c8cff467199", "rrf1500": "623502d0dbad5ff7", "rag1500": "b39fb5ceac50de4a"}, "gpt4_c27434e8": {"ua1500": "03869899fe8dd001", "rrf1500": "c5508ed48ba09a7a", "rag1500": "9ed1fab10f841ab6"}, "982b5123_abs": {"ua1500": "448ea160bc93e453", "rrf1500": "8bd6b5fc74f9cea8", "rag1500": "3a8201bdb3c2c7fd"}, "6a1eabeb": {"ua1500": "8fc928e2147f5536", "rrf1500": "a6e47042f528a952", "rag1500": "4ab6933f5d835662"}, "6aeb4375": {"ua1500": "fa8def424d89704d", "rrf1500": "7da80d47f82c6715", "rag1500": "9227bd821ab8fcea"}, "830ce83f": {"ua1500": "d5094087410f9624", "rrf1500": "2122e715b3df6672", "rag1500": "0094f4abcc3511d3"}, "852ce960": {"ua1500": "a2b3eaeaf44470cd", "rrf1500": "9a836a703e99df2e", "rag1500": "8b7a68e8e681422c"}, "945e3d21": {"ua1500": "0615e7645620ae72", "rrf1500": "560fddda8425882c", "rag1500": "abe8dbbbc167f1e8"}, "d7c942c3": {"ua1500": "6e7b4c02d17e94ed", "rrf1500": "971ad34657a22c18", "rag1500": "5e8d182bc245fc37"}, "71315a70": {"ua1500": "e42bdc29d0dc2711", "rrf1500": "2dac4c5f885e4396", "rag1500": "701ce2b5570b3189"}, "89941a93": {"ua1500": "e1065e5a5fc12da4", "rrf1500": "782be2ce505ee84e", "rag1500": "624bcd04cb6ade3a"}, "ce6d2d27": {"ua1500": "3eb4f01e3a80fc37", "rrf1500": "cee8de3592c97a4f", "rag1500": "3a112cc24a191c14"}, "9ea5eabc": {"ua1500": "e5ff5dd5cbd46fae", "rrf1500": "d3a3954f22467307", "rag1500": "16227105edcdab84"}, "07741c44": {"ua1500": "d9704a96554261f2", "rrf1500": "a8046a56c0416b5e", "rag1500": "0d2bdc3d5282a71a"}, "a1eacc2a": {"ua1500": "d8f71a3df86e8cd3", "rrf1500": "750c8118e1f198da", "rag1500": "6df70d71438cdf3b"}, "184da446": {"ua1500": "895cb704ebbfd058", "rrf1500": "4c44f8dc1e27c896", "rag1500": "a8a283ec1faca7ad"}, "031748ae": {"ua1500": "16170c480cb92bec", "rrf1500": "03bfe5c8739e42dc", "rag1500": "6a2e1e187bc7b627"}, "4d6b87c8": {"ua1500": "9fd9aa417a9b7453", "rrf1500": "788a3f1c6ff78e32", "rag1500": "24dac39a47a5bd54"}, "0f05491a": {"ua1500": "421525aa63a20db8", "rrf1500": "2102d8ec2ec9de43", "rag1500": "421525aa63a20db8"}, "08e075c7": {"ua1500": "bc979535f7c0d651", "rrf1500": "f2900f34ca34eb4f", "rag1500": "5391bd20a8242ddd"}, "f9e8c073": {"ua1500": "b46dbdec49fde36c", "rrf1500": "b46dbdec49fde36c", "rag1500": "9a3cdeb981a5fb43"}, "41698283": {"ua1500": "54473fd1f099f961", "rrf1500": "c91d05683e4b1292", "rag1500": "da86a2804fadd968"}, "2698e78f": {"ua1500": "f89992de7cd49e9b", "rrf1500": "fd5966b7599454cb", "rag1500": "fa99b6456cc2ad57"}, "b6019101": {"ua1500": "01b9c7f9f8538538", "rrf1500": "ff95a54578415114", "rag1500": "c5d80c9e6d008551"}, "45dc21b6": {"ua1500": "892f5dc360067494", "rrf1500": "4877746e086a897b", "rag1500": "96e0975008384ad2"}, "5a4f22c0": {"ua1500": "20ddc2faf12c5f41", "rrf1500": "052bb74521f6ca3f", "rag1500": "39f5981881d08ced"}, "6071bd76": {"ua1500": "135c469cc0fbf0c8", "rrf1500": "14bfad1ef781926d", "rag1500": "135c469cc0fbf0c8"}, "e493bb7c": {"ua1500": "9f5ef48acd53bbcb", "rrf1500": "bde0a0c543c6fa35", "rag1500": "9f5ef48acd53bbcb"}, "618f13b2": {"ua1500": "5c1b73c97c3947c1", "rrf1500": "4fc393afaef0bfc0", "rag1500": "cf78110d7e5f8403"}, "72e3ee87": {"ua1500": "4659e812d2eae3ed", "rrf1500": "943b9e4c9cb3b1ce", "rag1500": "e3c1e72db4b03908"}, "c4ea545c": {"ua1500": "297d78409622105f", "rrf1500": "c57228e3d7aaa712", "rag1500": "72bc6901dd75e81d"}, "01493427": {"ua1500": "aa3081518cdcaac0", "rrf1500": "9e8026b97d737fe5", "rag1500": "96cf829697d0bf27"}, "6a27ffc2": {"ua1500": "948e5dccf389e9a8", "rrf1500": "5f19b14c3875ffab", "rag1500": "f6a3eb0664fd031d"}, "2133c1b5": {"ua1500": "84e3391004515cf5", "rrf1500": "3a57edd393969ae2", "rag1500": "6af296d119146a37"}, "18bc8abd": {"ua1500": "19a439d8acbd65b9", "rrf1500": "830917c89f6730c2", "rag1500": "830917c89f6730c2"}, "db467c8c": {"ua1500": "5945a559db8c9f7e", "rrf1500": "8021cca944c68032", "rag1500": "35f784a90a8b65b6"}, "7a87bd0c": {"ua1500": "39a89275a6a8764b", "rrf1500": "812fcb0eca1c06ca", "rag1500": "802c28631b109649"}, "e61a7584": {"ua1500": "ebad2f88a7506d9c", "rrf1500": "2b1db66a0009f559", "rag1500": "0caff6b1db0d0040"}, "1cea1afa": {"ua1500": "8b0fb9f118bcd077", "rrf1500": "e66f3d09b7422818", "rag1500": "5091687e899ad7f1"}, "ed4ddc30": {"ua1500": "777b8753b3325c0b", "rrf1500": "4ece82a3a99a18dc", "rag1500": "c5a24bfd3c430d5b"}, "8fb83627": {"ua1500": "df010efcedca4137", "rrf1500": "fdec5f78a1c8b46c", "rag1500": "f18b46ee9dd8b936"}, "b01defab": {"ua1500": "e1446f3a2c0a6838", "rrf1500": "111b7c1e0f73d3c7", "rag1500": "4dbc4846a956be1c"}, "22d2cb42": {"ua1500": "e126aae57320bfcd", "rrf1500": "c4eae0fd49b8c866", "rag1500": "e126aae57320bfcd"}, "0e4e4c46": {"ua1500": "ceaaaf941150bf77", "rrf1500": "cd93efe8ac45cd4f", "rag1500": "67609c05b954955c"}, "4b24c848": {"ua1500": "36279252eedcf6fe", "rrf1500": "0f30f47282b33e23", "rag1500": "66195eb7e59d2a82"}, "7e974930": {"ua1500": "7862e7b942b08bca", "rrf1500": "2831f5d372bc57a6", "rag1500": "b22ee4823d97a58e"}, "603deb26": {"ua1500": "1ae0fe32dc73e00e", "rrf1500": "402717bba824d606", "rag1500": "60fbbd6ea30f1813"}, "59524333": {"ua1500": "fba66cf2220c0707", "rrf1500": "2e604df0ff60216c", "rag1500": "47a849e423fc353f"}, "5831f84d": {"ua1500": "b11d82a84d11992f", "rrf1500": "369d680056ed3ecb", "rag1500": "83be26f259d6210f"}, "eace081b": {"ua1500": "92c74991043e945a", "rrf1500": "10d660e996a4635d", "rag1500": "35d7bea6b690a180"}, "affe2881": {"ua1500": "fed6fa67d6fcd19f", "rrf1500": "ced5742993094813", "rag1500": "9f596d7f6ac4e673"}, "50635ada": {"ua1500": "2fffd4af10c879c4", "rrf1500": "f3ef3c5f8cd96862", "rag1500": "c337e7da8df65a1f"}, "e66b632c": {"ua1500": "a4bc122543fbfda0", "rrf1500": "2aff68757f742c52", "rag1500": "4fd08d71d1af9e86"}, "0ddfec37": {"ua1500": "9daff6b612de94ae", "rrf1500": "02f0153a35333308", "rag1500": "9adf0af4fcee6d6b"}, "f685340e": {"ua1500": "88c6ea39597ac56f", "rrf1500": "53d29d3b0ee88d53", "rag1500": "db9c283a7f65d627"}, "cc5ded98": {"ua1500": "9940dfcf9819a463", "rrf1500": "107f86d6845008c9", "rag1500": "8e96152f032dd4a8"}, "dfde3500": {"ua1500": "dca664ec343a6dc6", "rrf1500": "6d6efa417518751e", "rag1500": "cb647f5986b0b227"}, "69fee5aa": {"ua1500": "ec683a84b0cdd742", "rrf1500": "d4dd7eee83f84afd", "rag1500": "eec5227fbd14389a"}, "7401057b": {"ua1500": "d67a87f989a94e70", "rrf1500": "35757e43c72923b0", "rag1500": "35757e43c72923b0"}, "cf22b7bf": {"ua1500": "02d99e505161e25d", "rrf1500": "8e02ce90e47bc4c9", "rag1500": "c43c9b41bb0eabb5"}, "a2f3aa27": {"ua1500": "4af20117e3ad96ae", "rrf1500": "beb1239fe8039dc6", "rag1500": "2d25291f80456944"}, "c7dc5443": {"ua1500": "261c8f10d03facd1", "rrf1500": "f4b8b34c4988cdc1", "rag1500": "d243ce70096f68e9"}, "06db6396": {"ua1500": "903d8babadc64ed5", "rrf1500": "8d50d2b845f1eedc", "rag1500": "c0fffbe7e31c7978"}, "3ba21379": {"ua1500": "08ca31bb9593fa27", "rrf1500": "e55162892ab99f86", "rag1500": "4dc85328c4597740"}, "9bbe84a2": {"ua1500": "c6f5233e6250ddf6", "rrf1500": "e18f4758fcd566af", "rag1500": "4ab1e52940199a82"}, "10e09553": {"ua1500": "c7fbaf953219a88e", "rrf1500": "7462885b9d74653a", "rag1500": "43308b2af9a6fb58"}, "dad224aa": {"ua1500": "0507680e2d2015ed", "rrf1500": "e95f5c0927035efe", "rag1500": "2f8bfa17a7e8e5ff"}, "ba61f0b9": {"ua1500": "a8d29d5849bd2566", "rrf1500": "09feb51923a9d636", "rag1500": "9128b4070d8937d0"}, "42ec0761": {"ua1500": "0f6b0007615d32ce", "rrf1500": "ea8f95dc9d65b039", "rag1500": "1369835c13ea8e50"}, "5c40ec5b": {"ua1500": "c97e962d6bbccede", "rrf1500": "9503037121b1eda2", "rag1500": "b545945eaf0b55f9"}, "c6853660": {"ua1500": "3e0e452538a0105c", "rrf1500": "26349fa08c40e7b2", "rag1500": "a7f1e96993fcaac8"}, "26bdc477": {"ua1500": "261d5c1a424dc399", "rrf1500": "9763a98d7eeb48d1", "rag1500": "427dc4e30d33782e"}, "0977f2af": {"ua1500": "63480ca439aa703e", "rrf1500": "9dd785e5d3d13355", "rag1500": "1efd8c74b3a9e640"}, "6aeb4375_abs": {"ua1500": "d5929b227de6284c", "rrf1500": "53a40b349c667147", "rag1500": "0c13a259e557805b"}, "031748ae_abs": {"ua1500": "d8009909262ec8ab", "rrf1500": "594edb96f764fb68", "rag1500": "95fdc725fa9e8de7"}, "2698e78f_abs": {"ua1500": "5f5b54366dd5b651", "rrf1500": "ba7c84ff688c0ca7", "rag1500": "8b34265006214602"}, "2133c1b5_abs": {"ua1500": "bbfc6b5a7467ab8b", "rrf1500": "8140161481602f61", "rag1500": "cffd091b0009036d"}, "0ddfec37_abs": {"ua1500": "7af0453aef38b759", "rrf1500": "7daa7174c5e5cf14", "rag1500": "7e8d2586043cbcdc"}, "f685340e_abs": {"ua1500": "b4125e459f89babc", "rrf1500": "ed77819b430f619a", "rag1500": "d3331eb5c7665bea"}, "89941a94": {"ua1500": "6f042b9619aed322", "rrf1500": "5f6d16ffafab0316", "rag1500": "3edc687e9a48a489"}, "07741c45": {"ua1500": "dd17c14f6515aca0", "rrf1500": "db28ee166e4bba75", "rag1500": "0d30850a8a543a3e"}, "89527b6b": {"ua1500": "314a0608f722ccdb", "rrf1500": "d6db4765172837af", "rag1500": "7998dd2909aeda6d"}, "4c36ccef": {"ua1500": "99745e343e4feb91", "rrf1500": "68f2ef2c122765dc", "rag1500": "5ce030361145147c"}, "6ae235be": {"ua1500": "960ea7816fdfbde6", "rrf1500": "c4f811e03876a8d3", "rag1500": "d41b5407c7cb596a"}, "1903aded": {"ua1500": "5bb33298b59c849a", "rrf1500": "10c0677bbc85adb7", "rag1500": "6a847780d925dbb7"}, "0e5e2d1a": {"ua1500": "ce9cdeeda20f4c23", "rrf1500": "30a947d6bd4e858c", "rag1500": "436d12bead9c3310"}, "fea54f57": {"ua1500": "5e952f3f671d38b7", "rrf1500": "db6ea1e949300faa", "rag1500": "11353c0f09377d88"}, "cc539528": {"ua1500": "d667789f8218a636", "rrf1500": "10d68e47166cc809", "rag1500": "9dfa387f3aee5202"}, "18dcd5a5": {"ua1500": "4c649d261a113d74", "rrf1500": "20189269ad53027a", "rag1500": "6100e9d4814da6b6"}, "1d4da289": {"ua1500": "ac36fb5d42f784a2", "rrf1500": "e5fbdd9a074b58aa", "rag1500": "c01bc2dc83df63b6"}, "71a3fd6b": {"ua1500": "a8af509a5416c5bf", "rrf1500": "34c790f1daa6aae1", "rag1500": "34c5d7bc94c6d804"}, "1568498a": {"ua1500": "6ed8889f0da18741", "rrf1500": "e94e67887b40f1f6", "rag1500": "a8212d2e9769fdc9"}, "6222b6eb": {"ua1500": "7f70ce717d1e2064", "rrf1500": "63b289fd911b9748", "rag1500": "349b6cdb17a61e28"}, "e982271f": {"ua1500": "4723817c451b7118", "rrf1500": "e5afaf9735bc0814", "rag1500": "804f9d2601c10b06"}, "352ab8bd": {"ua1500": "00588961ae147f25", "rrf1500": "25d773a804008785", "rag1500": "00588961ae147f25"}, "a40e080f": {"ua1500": "bb24856f24b99060", "rrf1500": "1eb8e4c5683f8574", "rag1500": "84ff76e231134f32"}, "41275add": {"ua1500": "1ae73e68c15cbc57", "rrf1500": "4c8ccc105dd92e4b", "rag1500": "557fa5ae21cd79fe"}, "4baee567": {"ua1500": "49c72d2d3f647396", "rrf1500": "c3e156ff0a9e865e", "rag1500": "1beab9b0773a8d36"}, "c8f1aeed": {"ua1500": "0284d78482cd6170", "rrf1500": "c4a7fcf765c8283a", "rag1500": "c200bf63bd34f241"}, "eaca4986": {"ua1500": "d5a37f8ca63fc12a", "rrf1500": "3985688baa8ee6a9", "rag1500": "196e0f9342b28cd9"}, "e48988bc": {"ua1500": "aff9730e72722b64", "rrf1500": "23c73dcfa077a4c0", "rag1500": "549b1a7a8f41a959"}}''')
if CONFIG["split"] != "dev" or CONFIG["unseal"]:                # F1 is a dev test: never the holdout
    raise ValueError(CONFIG["split"])
if CONFIG["split"] == "holdout" and (CONFIG["unseal"] != SEAL_KEY or EXPECT):
    raise PermissionError("the LongMemEval holdout is sealed until the freeze (CONFIG['unseal'] only in the sealed kernel)")
KAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) and not os.environ.get("DAMA_LMEM_OUT")
OUT = Path("/kaggle/working") if KAGGLE else Path(os.environ.get("DAMA_LMEM_OUT", "out_local"))
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
R = {"config": CONFIG, "errors": {}, "notes": [], "settings": {}}
ARMS = tuple(CONFIG["arms"].split(","))


def hours():
    return (time.time() - T0) / 3600


def log(*a):
    msg = f"[{(time.time() - T0) / 60:7.1f} min] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(msg + "\n")


def save():
    (OUT / f"results_sealed_lme_{CONFIG['split']}.json").write_text(json.dumps(R, indent=1, default=str))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ijson"], check=False)


def code_root():
    hits = glob.glob("/kaggle/input/**/dama_model/memory.py", recursive=True)
    return Path(min(hits, key=len)).parents[1] if hits else Path(__file__).resolve().parents[2]


root = code_root()
code = root / "code" if (root / "code").exists() else root
sys.path.insert(0, str(code))
exp = root / "experiments" if (root / "experiments").exists() else Path(glob.glob("/kaggle/input/**/experiments", recursive=True)[0])
sys.path.insert(0, str(exp / "v2_2026-10-28"))
import numpy as np                                        # noqa: E402
import v2lib as L                                         # noqa: E402  the loader every run used
from dama_model.memory import (DamaMemory, base_id, unique_turn_ids, PACKET_HEAD, READER_MAX_NEW, ntok, pack, parse_answer, render,  # noqa: E402
                               strip_id)


def fetch(env, url, name):
    p = Path(os.environ.get(env, f"/tmp/{name}"))
    if not p.exists():
        t = time.time()
        urllib.request.urlretrieve(url, p)
        log(f"downloaded {name}: {p.stat().st_size / 2**30:.2f} GiB in {(time.time() - t) / 60:.1f} min")
    return p


def data():
    """S's questions of CONFIG["split"]: holdout = all 282; dev = N_DEV fixed dev questions (sorted qids, seed 5 sample)."""
    import random
    s_path = fetch("DAMA_LMEM_S", L.LME_URL, "longmemeval_s_cleaned.json")
    R["settings"]["sha256"] = {"s": sha256(s_path)}
    meta = L.lme_splits(s_path)
    split = CONFIG["split"]
    qids = sorted(m["qid"] for m in meta if m["split"] == split)
    if split == "dev":
        if KAGGLE and len(qids) != 218:
            raise ValueError(f"S dev split has {len(qids)} questions, not run 3's 218")
        qids = sorted(random.Random(5).sample(qids, min(int(CONFIG["n_dev"]), len(qids))))
    elif len(qids) != 282:
        raise ValueError(f"holdout has {len(qids)} questions, not 282")
    qids = qids[:int(os.environ.get("DAMA_LMEM_N", 10**9))]
    items = [it for it in L.load_lme(s_path, want=(split,), meta=meta) if it["qid"] in set(qids)]
    if any(it["split"] != split for it in items) or len(items) != len(qids):
        raise ValueError("split mismatch")
    R["settings"]["data"] = {"split": split, "questions": len(items), "qids_sha": hashlib.sha256(" ".join(qids).encode()).hexdigest()[:16],
                             "turns": {"median": int(np.median([len(i["turns"]) for i in items])), "max": max(len(i["turns"]) for i in items)},
                             "types": {t: sum(i["type"] == t for i in items) for t in sorted({i["type"] for i in items})}}
    log("data:", R["settings"]["data"]); save()
    return items


def turns_of(ts):     # Rule R (README of dama_release_2026-11-27): repeated sessions get their own IDs
    return unique_turn_ids([{k: t[k] for k in ("dia", "session", "date", "date_raw", "speaker", "text") if k in t} for t in ts])


def packet_text(by, ids):
    return PACKET_HEAD + "\n".join(render(by[d], True) for d in ids)


def dama_arms(items, dev):
    """ua1500 and rrf1500 from one index per history (the selector set to None reuses the built pool)."""
    import torch
    sel = os.environ.get("DAMA_LMEM_SELECTOR") or str(Path(min(glob.glob("/kaggle/input/**/synth_ua/model/selector.json", recursive=True), key=len)).parent)
    R["settings"]["selector_dir"] = sel
    base = DamaMemory.load(sel, device=dev)
    w = DamaMemory(base.encode_docs, base.encode_query, base.selector)       # warm-up, untimed
    w.add(turns_of(items[0]["turns"][:80])); w.packet("What did we talk about first?")
    P, info = {"ua1500": {}, "rrf1500": {}, "dense1500": {}, "ce0_1500": {}, "ua1500_t1": {}}, {}
    ce0 = ce0_selector(dev)
    GOLD = {"set": set()}                                   # gold line texts (as the selector sees them) of the current question
    s_gold, s_drop = forced(base.selector, GOLD, 2.0), forced(base.selector, GOLD, -2.0)
    P["gold1500"], P["drop1500"] = {}, {}
    for k, it in enumerate(items):
        m = DamaMemory(base.encode_docs, base.encode_query, base.selector)
        m.add(turns_of(it["turns"]))
        by = {t["dia"]: t for t in m.turns}
        t = time.perf_counter()
        ua = m.packet(it["question"])
        total = (time.perf_counter() - t) * 1000
        m.selector = None
        rrf = m.packet(it["question"])
        m.selector = ce0
        ce = m.packet(it["question"])
        ev0 = set(it["evidence"])
        GOLD["set"] = {strip_id(m._reader.texts[i]) for i, t in enumerate(m.turns) if base_id(t["dia"]) in ev0}
        m.selector = s_gold
        gd = m.packet(it["question"])
        m.selector = s_drop
        dr = m.packet(it["question"])
        ng = len(GOLD["set"])
        GOLD["set"] = set()
        r = m._reader                                      # dense1500: bge cosine over every turn (the index's vectors)
        d_ids = sorted(int(i) for i in pack(r.vectors @ np.asarray(m.encode_query([it["question"]])[0], dtype=np.float32), [int(c) for c in r.ntok[:r.n]], 1500))
        dn = {"ids": [m.turns[i]["dia"] for i in d_ids]}
        dn.update(text=packet_text(by, dn["ids"]), tokens=sum(ntok(render(by[d])) + 1 for d in dn["ids"]))
        ev = set(it["evidence"])
        for arm, pk in (("ua1500", ua), ("rrf1500", rrf), ("ce0_1500", ce), ("dense1500", dn), ("gold1500", gd), ("drop1500", dr), ("ua1500_t1", {**ua, "text": add_relative_days(ua["text"], it["date"], "the question")})):
            P[arm][it["qid"]] = {"text": pk["text"], "ids": pk["ids"], "tokens": pk["tokens"],
                                 "evidence_all": (ev <= set(map(base_id, pk["ids"]))) if ev else None}
        info[it["qid"]] = {"lines": len(m.turns), "history_tokens": sum(ntok(render(t)) + 1 for t in m.turns),
                           "index_ms": ua["ms"]["index"], "per_question_ms": total - ua["ms"]["index"], "evidence_p": ua["evidence_p"], "gold_lines": ng}
        del m, by
        if k % 10 == 0:
            log(f"dama {k + 1}/{len(items)}: lines {info[it['qid']]['lines']}, index {info[it['qid']]['index_ms'] / 1000:.1f} s, "
                f"question {info[it['qid']]['per_question_ms']:.0f} ms"); save()
        if hours() > CONFIG["rag_stop_h"]:
            R["notes"].append(f"dama arms stopped at {k + 1} of {len(items)}: time"); break
    base.selector = None
    del base, w, ce0, s_gold, s_drop
    import gc
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    return P, info


def ce0_selector(dev):
    """The untrained base reranker as a DamaMemory selector: pointwise sigmoid scores on the lines the selector would
    read (same pool, same read cap), as e2e run 3's ce0_1500."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from dama_model.selector import _config
    tok = AutoTokenizer.from_pretrained(CONFIG["ce_id"])
    m = AutoModelForSequenceClassification.from_pretrained(CONFIG["ce_id"], config=_config(CONFIG["ce_id"])).to(dev).eval()
    if dev == "cuda":
        m.half()

    def score(items):
        probs = []
        for q, lines in items:
            out = []
            for s in range(0, len(lines), 128):
                b = tok([q] * len(lines[s:s + 128]), lines[s:s + 128], truncation=True, max_length=256, padding=True, return_tensors="pt").to(dev)
                with torch.no_grad():
                    out += m(**b).logits.float().view(-1).cpu().tolist()
            probs.append(1 / (1 + np.exp(-np.asarray(out, dtype=float))))
        return probs, [None] * len(items)
    return score


def prank(x):
    """Percentile ranks in [0, 1] (ties share their mean rank)."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return np.full(len(x), 0.5)
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    _, inv = np.unique(x, return_inverse=True)
    return (np.bincount(inv, r) / np.bincount(inv))[inv] / (len(x) - 1)



# ---- T1 relative-day tags (inlined from t1dates.py) ----

import datetime as _dt
import re as _re_t1

_MONTHS = {m: i for i, m in enumerate(("January", "February", "March", "April", "May", "June", "July", "August", "September",
                                        "October", "November", "December"), 1)}
_LINE = _re_t1.compile(r"^(\[m:[^\]]*\] )\((.*)$")
_YMD = _re_t1.compile(r"^(\d{4})/(\d{1,2})/(\d{1,2})")
_DMY = _re_t1.compile(r"^(\d{1,2}) ([A-Z][a-z]+) (\d{4})")


def parse_date(s):
    s = (s or "").strip().lstrip("(")
    m = _YMD.match(s)
    if m:
        return _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = _DMY.match(s)
    if m and m.group(2) in _MONTHS:
        return _dt.date(int(m.group(3)), _MONTHS[m.group(2)], int(m.group(1)))
    return None


def tag(n, what):
    if n == 0:
        return f"[same day as {what}]"
    d = "day" if abs(n) == 1 else "days"
    return f"[{n} {d} before {what}]" if n > 0 else f"[{-n} {d} after {what}]"


def add_relative_days(text, ref, what):
    """text: a packet (header lines are kept); ref: a date string or datetime.date; what: 'the question' or similar."""
    ref = ref if isinstance(ref, _dt.date) else parse_date(ref)
    if ref is None:
        return text
    out = []
    for line in text.split("\n"):
        m = _LINE.match(line)
        d = parse_date(m.group(2)) if m else None
        out.append(f"{m.group(1)}{tag((ref - d).days, what)} ({m.group(2)}" if d else line)
    return "\n".join(out)


def forced(sel, GOLD, value):
    """C1: the shipped selector's scores, with every line whose text is a gold evidence line of the current question
    set to `value` (2.0: packed first; -2.0: below every pool line, never packed)."""
    def score(items):
        probs, win = sel(items)
        out = []
        for (q, lines), p in zip(items, probs):
            p = np.array(p, dtype=np.float64)
            for j, l in enumerate(lines):
                if l in GOLD["set"]:
                    p[j] = value
            out.append(p)
        return out, win
    return score


def fuse_selector(ua, ce0):
    """F1: the mean of synth_ua's and the untrained reranker's percentile ranks per question (no tuned weight);
    the evidence probability (window) stays synth_ua's."""
    def score(items):
        pu, win = ua(items)
        pc, _ = ce0(items)
        return [0.5 * prank(a) + 0.5 * prank(b) for a, b in zip(pu, pc)], win
    return score


def rag_arm(items, dev, s_check=()):
    """Run 3's rag_lines over the M histories, on both GPUs (one model per GPU, half of the questions each)."""
    import torch
    from sentence_transformers import SentenceTransformer
    devs = [f"cuda:{i}" for i in range(torch.cuda.device_count())] if dev == "cuda" else ["cpu"]
    out, lock, done = {}, threading.Lock(), [0]

    check = {}

    def work(d, part, extra=()):
        m = SentenceTransformer(CONFIG["rag_id"], device=d)
        if d.startswith("cuda"):
            m.half()
        m.max_seq_length = 512
        for it in extra:                          # S parity: run 3's rag1500 packets on the same S histories
            turns = unique_turn_ids(it["turns"])      # Rule R
            E = m.encode([strip_id(render(t)) for t in turns], batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
            qv = m.encode([it["question"]], prompt_name="query" if "query" in (m.prompts or {}) else None, normalize_embeddings=True, convert_to_numpy=True)[0]
            ids = sorted((turns[int(i)]["dia"] for i in pack(E @ qv, [ntok(render(t)) + 1 for t in turns], 1500)),
                         key={t["dia"]: j for j, t in enumerate(turns)}.get)
            check[it["qid"]] = {"identical": None}
        for it in part:
            if hours() > CONFIG["rag_stop_h"]:
                return
            turns = unique_turn_ids(it["turns"])      # Rule R
            E = m.encode([strip_id(render(t)) for t in turns], batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
            qv = m.encode([it["question"]], prompt_name="query" if "query" in (m.prompts or {}) else None, normalize_embeddings=True, convert_to_numpy=True)[0]
            ids = sorted((turns[int(i)]["dia"] for i in pack(E @ qv, [ntok(render(t)) + 1 for t in turns], 1500)),
                         key={t["dia"]: j for j, t in enumerate(turns)}.get)
            by, ev = {t["dia"]: t for t in turns}, set(it["evidence"])
            with lock:
                out[it["qid"]] = {"text": packet_text(by, ids), "ids": ids, "tokens": sum(ntok(render(by[x])) + 1 for x in ids),
                                  "evidence_all": (ev <= set(map(base_id, ids))) if ev else None}
                done[0] += 1
                if done[0] % 10 == 0:
                    log(f"rag {done[0]}/{len(items)}")
    t = time.time()
    def safe(*a):
        try:
            work(*a)
        except Exception as e:                                  # recorded, not mistaken for a time stop
            R["errors"][f"rag_{a[0]}"] = f"{type(e).__name__}: {str(e)[:300]}"
    th = [threading.Thread(target=safe, args=(d, items[i::len(devs)], s_check if i == 0 else ())) for i, d in enumerate(devs)]
    for x in th:
        x.start()
    for x in th:
        x.join()
    R["settings"]["rag"] = {"model": CONFIG["rag_id"], "done": len(out), "of": len(items), "minutes": round((time.time() - t) / 60, 1), "devices": devs,
                            "s_parity": {"identical": sum(v["identical"] for v in check.values()), "of": len(check),
                                         "min_jaccard": min([v["jaccard"] for v in check.values()] or [None]), "rows": check}}
    log("rag S parity:", R["settings"]["rag"]["s_parity"]["identical"], "of", len(check))
    if len(out) < len(items):
        R["notes"].append(f"rag1500 finished {len(out)} of {len(items)} questions: time")
    gc_cuda()
    return out


def gc_cuda():
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def read_and_judge(items, P):
    import random
    global ORDER
    ORDER = list(items)
    random.Random(13).shuffle(ORDER)
    sys.path.insert(0, str(exp / "v3b_2026-11-01"))
    import dama_paper_v3b as B3
    if not B3.Bm.install_vllm(B3.VLLM):
        R["errors"]["vllm"] = "install failed"; return {}
    tmpl = DamaMemory(None, None)
    ROWS = {}
    srv = B3.Srv(CONFIG["reader"], "0,1", 8016, max_len=int(CONFIG["reader_len"]), util=0.92, max_seqs=64)
    if not srv.start():
        R["errors"]["reader"] = "did not serve"; return {}
    try:
        cli = B3.Cli(CONFIG["reader"], 8016, conc=48)
        for arm in ARMS:
            if hours() > CONFIG["reader_by_h"]:
                R["notes"].append(f"{arm} not read: time"); continue
            qs = [it for it in ORDER if it["qid"] in P.get(arm, {})]
            t, got, done_qs = time.time(), [], []
            for k in range(0, len(qs), 96):                       # time check inside the arm: a cut arm reads a random subset
                if hours() > CONFIG["reader_by_h"]:
                    R["notes"].append(f"{arm} stopped at {len(done_qs)} of {len(qs)}: time"); break
                part = qs[k:k + 96]
                g, _, _ = cli([tmpl.messages(it["question"], "assistant", it["date"], P[arm][it["qid"]]) for it in part], max_new=READER_MAX_NEW["assistant"])
                got += g; done_qs += part
            qs = done_qs
            ROWS[arm] = [{"method": arm, "qid": it["qid"], "bench": "lme", "type": it["type"], "abs": it["abs"], "question": it["question"],
                          "gold": it["gold"], "raw": g, "answer": parse_answer(g), "parsed": "ANSWER:" in (g or ""),
                          "input_tokens": P[arm][it["qid"]]["tokens"], "evidence_all": P[arm][it["qid"]]["evidence_all"]}
                         for it, g in zip(qs, got)]
            R["settings"].setdefault("read_minutes", {})[arm] = round((time.time() - t) / 60, 1)
            log(f"read {arm}: {len(qs)} questions in {(time.time() - t) / 60:.1f} min"); write_rows(ROWS); save()
    finally:
        srv.stop()
    judges = {"qwen": B3.JUDGE_ID, "llama": "unsloth/Llama-3.1-8B-Instruct"}
    for jk, model in judges.items():
        if hours() > CONFIG["limit_h"] - 0.25:
            R["notes"].append(f"judge {jk} skipped: time"); continue
        j = B3.Srv(model, "0,1", 8016, max_len=8192, util=0.90, max_seqs=128)
        if not j.start():
            R["errors"][f"judge_{jk}"] = f"{model} did not serve"; continue
        try:
            jc = B3.Cli(model, 8016, conc=64)
            for rs in ROWS.values():
                B3.Bm.judge(jc, rs)
                for r in rs:
                    r[f"{jk}_label"] = bool(r["qwen_correct"])
        finally:
            j.stop()
    for rs in ROWS.values():
        for r in rs:
            got = [r[f"{jk}_label"] for jk in judges if f"{jk}_label" in r]
            r["correct_mean"] = float(np.mean(got)) if got else None
    R["settings"]["judges"] = judges
    return ROWS


def write_rows(ROWS):
    for arm, rs in ROWS.items():
        with open(OUT / f"sealed_lme_{CONFIG['split']}_{arm}.jsonl", "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")


def parity(P):
    """Dress rehearsal only: each arm's packet text against e2e run 3's (SHA-256 prefix). Report only."""
    if not EXPECT:
        return
    out = {}
    for arm in ("ua1500", "rrf1500"):
        got = {q: hashlib.sha256(v["text"].encode()).hexdigest()[:16] for q, v in P.get(arm, {}).items()}
        same = [q for q in got if EXPECT.get(q, {}).get(arm) == got[q]]
        out[arm] = {"identical": len(same), "of": len(got), "differ": [q for q in got if q not in same][:10]}
    R["checks"] = {"run3_packet_parity": out}
    log("parity with run 3:", {a: f"{v['identical']}/{v['of']}" for a, v in out.items()}); save()


def main():
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    R["env"] = {"device": dev, "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "torch": torch.__version__}
    items = data()
    P, info = dama_arms(items, dev)
    with open(OUT / "sealed_lme_info.jsonl", "w") as f:
        for q, v in info.items():
            f.write(json.dumps({"qid": q, **v}) + "\n")
    R["settings"]["dama_minutes"] = round(hours() * 60, 1)
    R["settings"]["per_question_ms"] = {k: round(float(np.percentile([v["per_question_ms"] for v in info.values()], p)), 1) for k, p in (("p50", 50), ("p90", 90))}
    log("dama arms done:", {a: len(v) for a, v in P.items()}, R["settings"]["per_question_ms"]); save()
    parity(P)
    with open(OUT / "sealed_lme_packets.jsonl", "w") as f:       # ids only (the texts are rebuilt from the ids)
        for arm, v in P.items():
            for q, x in v.items():
                f.write(json.dumps({"arm": arm, "qid": q, "ids": x["ids"], "tokens": x["tokens"], "evidence_all": x["evidence_all"]}) + "\n")
    R["settings"]["evidence_all"] = {a: round(float(np.mean([x["evidence_all"] for x in v.values() if x["evidence_all"] is not None])), 4)
                                     for a, v in P.items() if v}
    log("evidence in packet:", R["settings"]["evidence_all"]); save()
    if KAGGLE:
        ROWS = read_and_judge(items, P)
        write_rows(ROWS)
        report(ROWS)
    save()
    log("sealed lme done; errors:", R["errors"] or "none")


def report(ROWS):
    """Per arm accuracy (judge mean and each judge) and paired differences against ua1500 (95% bootstrap, seed 0)."""
    base = {r["qid"]: r for r in ROWS.get("ua1500", [])}
    lines = [f"# DAMA T1 relative dates ({CONFIG['reader']}), LongMemEval-S {CONFIG['split']} ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())})", "",
             "| arm | n | correct_mean | qwen | llama | ua1500 minus arm [95%] |", "|---|---|---|---|---|---|"]
    for arm, rs in ROWS.items():
        ok = [r for r in rs if r.get("correct_mean") is not None]
        mean = lambda k: round(100 * float(np.mean([float(r[k]) for r in ok])), 1) if ok and k in ok[0] else None
        d = np.array([base[r["qid"]]["correct_mean"] - r["correct_mean"] for r in ok if r["qid"] in base and base[r["qid"]].get("correct_mean") is not None])
        ci = ""
        if arm != "ua1500" and len(d):
            bt = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
            ci = f"{100 * d.mean():+.1f} [{100 * np.percentile(bt, 2.5):+.1f}, {100 * np.percentile(bt, 97.5):+.1f}] (n {len(d)})"
        lines.append(f"| {arm} | {len(ok)} | {mean('correct_mean')} | {mean('qwen_label')} | {mean('llama_label')} | {ci} |")
    lines += ["", f"- evidence in packet: `{json.dumps(R['settings'].get('evidence_all'))}`",
              f"- per-question packet ms (ua1500): `{json.dumps(R['settings'].get('per_question_ms'))}`",
              f"- parity with run 3: `{json.dumps({a: (v['identical'], v['of']) for a, v in R.get('checks', {}).get('run3_packet_parity', {}).items()})}`",
              f"- read minutes: `{json.dumps(R['settings'].get('read_minutes'))}`", f"- notes: `{json.dumps(R['notes'])}`", f"- errors: `{json.dumps(R['errors'], default=str)[:1500]}`"]
    text = "\n".join(lines) + "\n"
    (OUT / f"RESULTS_SEALED_LME_{CONFIG['split'].upper()}.md").write_text(text)
    print("=====BEGIN REPORT=====\n" + text + "=====END REPORT=====", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        R["errors"]["main"] = traceback.format_exc()[-3000:]
        log("ERROR", R["errors"]["main"])
        save()
        raise
