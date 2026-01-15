# st_benchmark/src/st_benchmark/constants/mosaic.py

from typing import Dict, List


### TO REMOVE
MOSAIC_WINDOW_SAMPLES: Dict[str, List[str]] = {
    "Bladder": [
        "CH_B_030a",
        "CH_B_033a",
        "CH_B_037a",
        "CH_B_046a",
        "CH_B_059a",
        "CH_B_062a",
        "CH_B_064a",
        "CH_B_068a",
        "CH_B_069a",
        "CH_B_074a",
        "CH_B_075a",
        "CH_B_079a",
        "CH_B_087a",
        "CH_B_041a",
        "CH_B_073a",
    ],
    "Ovarian": [
        "CR_O_003a",
        "CR_O_007a",
        "CR_O_011a",
        "CR_O_013a",
        "CR_O_021b",
        "CR_O_024a",
        "CR_O_025a",
        "CR_O_030b",
        "CR_O_031b",
        "CR_O_033a",
        "CR_O_035a",
        "CR_O_036b",
        "CR_O_037b",
        "CR_O_038a",
        "CR_O_040b",
    ],
    "Glioblastoma": [
        "CH_G_155a",
        "CH_G_168a",
        "CH_G_169a",
        "CH_G_173a",
        "CH_G_175a",
        "CH_G_177a",
        "CH_G_181a",
        "CH_G_183a",
    ],
    "Lymphoma": ["ER_D_108a", "ER_D_109a", "ER_D_118a", "ER_D_120a", "ER_D_138a"],
    "Mesothelioma": [
        "CH_M_123a",
        "CH_M_127a",
        "CH_M_129a",
        "CH_M_135a",
        "CH_M_137a",
        "CH_M_139a",
        "CH_M_141a",
        "CH_M_143a",
        "CH_M_145a",
        "CH_M_149a",
    ],
}

# Space Ranger-based sample IDs (from EGA downloads)
# These correspond to the actual Space Ranger output directories
MOSAIC_WINDOW_SPACERANGER_SAMPLES: Dict[str, List[str]] = {
    "Mesothelioma": [
        "MW_M_051a_vis",
        "MW_M_052a_vis",
        "MW_M_053a_vis",
        "MW_M_054a_vis",
        "MW_M_055a_vis",
        "MW_M_056a_vis",
        "MW_M_057a_vis",
        "MW_M_058a_vis",
        "MW_M_059a_vis",
        "MW_M_060a_vis",
    ],
    # Add other indications as they become available
   "Bladder": [
        "MW_B_001a_vis",
        "MW_B_002a_vis",
        "MW_B_003a_vis",
        "MW_B_004a_vis",
        "MW_B_005a_vis",
        "MW_B_006a_vis",
        "MW_B_007a_vis",
        "MW_B_008a_vis",
        "MW_B_009a_vis",
        "MW_B_010a_vis",
        "MW_B_011a_vis",
        "MW_B_012a_vis",
        "MW_B_013a_vis",
        "MW_B_014a_vis",
        "MW_B_015a_vis",
    ],
    "Ovarian": [
        "MW_O_016a_vis",
        "MW_O_017a_vis",
        "MW_O_018a_vis",
        "MW_O_019a_vis",
        "MW_O_020a_vis",
        "MW_O_021a_vis",
        "MW_O_022a_vis",
        "MW_O_023a_vis",
        "MW_O_024a_vis",
        "MW_O_025a_vis",
        "MW_O_026a_vis",
        "MW_O_027a_vis",
        "MW_O_028a_vis",
        "MW_O_029a_vis",
        "MW_O_030a_vis",
    ],
    "Glioblastoma": [
        "MW_G_031a_vis",
        "MW_G_032a_vis",
        "MW_G_033a_vis",
        "MW_G_034a_vis",
        "MW_G_035a_vis",
        "MW_G_036a_vis",
        "MW_G_037a_vis",
        "MW_G_038a_vis",
        "MW_G_039a_vis",
        "MW_G_040a_vis",
    ],
}

INDICATIONS: Dict[str, str] = {
    "Bladder": "bladder",
    "Glioblastoma": "gbm",
    "Mesothelioma": "meso",
    "Ovarian": "ovarian",
}

# HOSPITALS: Dict[str, str] = {
#     "Charité": "cr",
#     "Erlangen": "uker",
#     "CHUV": "chuv",
#     "Gustave Roussy": "gr",
# }

# HOSPITAL_PREFIX_TO_KEY: Dict[str, str] = {
#     "CH": "chuv",
#     "CR": "cr",
#     "MW": "chuv",  # MOSAIC Window EGA data - mapped to CHUV
# }
MOSAIC_WINDOW_INDICATION_TO_HOSPITAL: Dict[str, str] = {
    "Bladder": "CHUV",
    "Ovarian": "CR",
    "Glioblastoma": "CHUV",
    "Mesothelioma": "CHUV",
}

# INDICATION_PREFIX_TO_KEY: Dict[str, str] = {
#     "G":"gbm",
#     "B":"bladder",
#     "O":"ovarian",
#     "M":"meso",
# }

# INDICATION_KEY_FOR_CLINICAL_DATA: Dict[str, str] = {
#     "gbm":"GBM",
#     "bladder":"Bladder",
#     "ovarian":"Ovarian",
#     "meso":"MESO",
# }

# HOSPITAL_KEY_FOR_CLINICAL_DATA: Dict[str, str] = {
#     "chuv":"CHUV",
#     "cr":"CR",
# }

