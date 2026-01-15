"""Mapping between MOSAIC Window sample IDs and Space Ranger directories.

This module provides mappings between the sample IDs used in MOSAIC_WINDOW_SAMPLES
(e.g., CH_M_123a) and the actual Space Ranger output directory names (e.g., MW_M_051a_vis).
"""

from typing import Dict

# Mapping from MOSAIC Window sample IDs to Space Ranger directory names
# Format: {original_sample_id: spaceranger_directory_name}

MESOTHELIOMA_SAMPLE_MAPPING: Dict[str, str] = {
    "CH_M_123a": "MW_M_051a_vis",
    "CH_M_127a": "MW_M_052a_vis",
    "CH_M_129a": "MW_M_053a_vis",
    "CH_M_135a": "MW_M_054a_vis",
    "CH_M_137a": "MW_M_055a_vis",
    "CH_M_139a": "MW_M_056a_vis",
    "CH_M_141a": "MW_M_057a_vis",
    "CH_M_143a": "MW_M_058a_vis",
    "CH_M_145a": "MW_M_059a_vis",
    "CH_M_149a": "MW_M_060a_vis",
}

BLADDER_SAMPLE_MAPPING: Dict[str, str] = {
        "CH_B_030a": "MW_B_001a_vis",
        "CH_B_033a": "MW_B_002a_vis",
        "CH_B_037a": "MW_B_003a_vis",
        "CH_B_046a": "MW_B_004a_vis",
        "CH_B_059a": "MW_B_005a_vis",
        "CH_B_062a": "MW_B_006a_vis",
        "CH_B_064a": "MW_B_007a_vis",
        "CH_B_068a": "MW_B_008a_vis",
        "CH_B_069a": "MW_B_009a_vis",
        "CH_B_074a": "MW_B_010a_vis",
        "CH_B_075a": "MW_B_011a_vis",
        "CH_B_079a": "MW_B_012a_vis",
        "CH_B_087a": "MW_B_013a_vis",
        "CH_B_041a": "MW_B_014a_vis",
        "CH_B_073a": "MW_B_015a_vis",
    }

OVARIAN_SAMPLE_MAPPING: Dict[str, str] = {
    "CR_O_003a": "MW_O_016a_vis",
    "CR_O_007a": "MW_O_017a_vis",
    "CR_O_011a": "MW_O_018a_vis",
    "CR_O_013a": "MW_O_019a_vis",
    "CR_O_021b": "MW_O_020a_vis",
    "CR_O_024a": "MW_O_021a_vis",
    "CR_O_025a": "MW_O_022a_vis",
    "CR_O_030b": "MW_O_023a_vis",
    "CR_O_031b": "MW_O_024a_vis",
    "CR_O_033a": "MW_O_025a_vis",
    "CR_O_035a": "MW_O_026a_vis",
    "CR_O_036b": "MW_O_027a_vis",
    "CR_O_037b": "MW_O_028a_vis",
    "CR_O_038a": "MW_O_029a_vis",
    "CR_O_040b": "MW_O_030a_vis",
}

GLIOBLASTOMA_SAMPLE_MAPPING: Dict[str, str] = {
    "CH_G_155a": "MW_G_031a_vis",
    "CH_G_168a": "MW_G_032a_vis",
    "CH_G_169a": "MW_G_033a_vis",
    "CH_G_173a": "MW_G_034a_vis",
    "CH_G_175a": "MW_G_035a_vis",
    "CH_G_177a": "MW_G_036a_vis",
    "CH_G_181a": "MW_G_037a_vis",
    "CH_G_183a": "MW_G_038a_vis",
    "CH_G_190a": "MW_G_039a_vis",
    "CH_G_192a": "MW_G_040a_vis",
}

# Combined mapping by indication
SAMPLE_MAPPING_BY_INDICATION = {
    "Mesothelioma": MESOTHELIOMA_SAMPLE_MAPPING,
    "Bladder": BLADDER_SAMPLE_MAPPING,
    "Ovarian": OVARIAN_SAMPLE_MAPPING,
    "Glioblastoma": GLIOBLASTOMA_SAMPLE_MAPPING,
}

# Reverse mappings by indication
REVERSE_MAPPING_BY_INDICATION = {
    "Mesothelioma": {v: k for k, v in MESOTHELIOMA_SAMPLE_MAPPING.items()},
    "Bladder": {v: k for k, v in BLADDER_SAMPLE_MAPPING.items()},
    "Ovarian": {v: k for k, v in OVARIAN_SAMPLE_MAPPING.items()},
    "Glioblastoma": {v: k for k, v in GLIOBLASTOMA_SAMPLE_MAPPING.items()},
}


def get_spaceranger_id(original_id: str, indication: str) -> str:
    """Get Space Ranger directory name from MOSAIC Window sample ID.
    
    Parameters
    ----------
    original_id : str
        Original MOSAIC Window sample ID (e.g., "CH_M_123a")
    indication : str
        Indication name (e.g., "Mesothelioma")
    
    Returns
    -------
    str
        Space Ranger directory name (e.g., "MW_M_051a_vis")
    
    Raises
    ------
    ValueError
        If the sample ID or indication is not found in the mapping
    """
    if indication not in SAMPLE_MAPPING_BY_INDICATION:
        raise ValueError(
            f"Indication '{indication}' not found. Available: {list(SAMPLE_MAPPING_BY_INDICATION.keys())}"
        )
    
    mapping = SAMPLE_MAPPING_BY_INDICATION[indication]
    if original_id not in mapping:
        raise ValueError(
            f"Sample ID '{original_id}' not found for indication '{indication}'. "
            f"Available: {list(mapping.keys())}"
        )
    
    return mapping[original_id]


def get_original_id(spaceranger_id: str, indication: str) -> str:
    """Get original MOSAIC Window sample ID from Space Ranger directory name.
    
    Parameters
    ----------
    spaceranger_id : str
        Space Ranger directory name (e.g., "MW_M_051a_vis")
    indication : str
        Indication name (e.g., "Mesothelioma")
    
    Returns
    -------
    str
        Original MOSAIC Window sample ID (e.g., "CH_M_123a")
    
    Raises
    ------
    ValueError
        If the Space Ranger ID or indication is not found in the mapping
    """
    if indication not in REVERSE_MAPPING_BY_INDICATION:
        raise ValueError(
            f"Indication '{indication}' not found. Available: {list(REVERSE_MAPPING_BY_INDICATION.keys())}"
        )
    
    mapping = REVERSE_MAPPING_BY_INDICATION[indication]
    if spaceranger_id not in mapping:
        raise ValueError(
            f"Space Ranger ID '{spaceranger_id}' not found for indication '{indication}'. "
            f"Available: {list(mapping.keys())}"
        )
    
    return mapping[spaceranger_id]


if __name__ == "__main__":
    # Test mappings
    print("Mesothelioma Sample Mapping:")
    for orig, sr in MESOTHELIOMA_SAMPLE_MAPPING.items():
        print(f"  {orig} -> {sr}")
    
    print("\nTest mapping functions:")
    test_orig = "CH_M_123a"
    test_sr = get_spaceranger_id(test_orig, "Mesothelioma")
    print(f"  get_spaceranger_id('{test_orig}', 'Mesothelioma') = '{test_sr}'")
    
    test_back = get_original_id(test_sr, "Mesothelioma")
    print(f"  get_original_id('{test_sr}', 'Mesothelioma') = '{test_back}'")
    
    assert test_orig == test_back, "Round-trip mapping failed!"
    print("\n✓ Mapping tests passed!")

