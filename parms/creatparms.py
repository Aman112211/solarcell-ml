import re
import os

def extract_parameter_values(sbf_file, output_dir="params_output"):
    # Create output folder
    os.makedirs(output_dir, exist_ok=True)

    with open(sbf_file, 'r') as f:
        content = f.read()

    # Split by "Batch parameter" blocks
    param_blocks = re.split(r'Batch parameter', content)[1:]  # skip header
    print(f"Found {len(param_blocks)} parameters")

    # Outer list: one entry per iteration/block
    all_parameter_texts = []

    for i, block in enumerate(param_blocks):
        # Inner list: all text found between "parameter" and newline in this block
        current_block_parameters = []

        # Always add Label 1 and Label 2 first for each block
        label1_match = re.search(r'^\s*Label\s*1\s*:\s*(.+?)\s*$', block, re.IGNORECASE | re.MULTILINE)
        label2_match = re.search(r'^\s*Label\s*2\s*:\s*(.+?)\s*$', block, re.IGNORECASE | re.MULTILINE)
        current_block_parameters.append(label1_match.group(1).strip() if label1_match else "")
        current_block_parameters.append(label2_match.group(1).strip() if label2_match else "")

        matches = re.finditer(r'^\s*parameter\s+\d{1,4}\s*:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*$', block, re.IGNORECASE | re.MULTILINE)
        for match in matches:
            current_block_parameters.append(match.group(1).strip())

        all_parameter_texts.append(current_block_parameters)
        #print(f"Block {i}: {current_block_parameters}")

    #print("All extracted parameter texts:", all_parameter_texts)


    #print(param_blocks)  # Print last 1000 chars of first block for debugging
    print(all_parameter_texts[1][0:10])
    for i, param_texts in enumerate(all_parameter_texts):
        x="_".join([param_texts[0], param_texts[1]]).replace(" ", "")
        output_file = os.path.join(output_dir, f"{x}.txt")
        
        
        
        with open(output_file, 'w') as f:
            for text in param_texts[2:]:
                f.write(text + "\n") 
        print(f"✅ Saved parameters for block {i} to {output_file}")






# ===== USAGE =====
extract_parameter_values("lhs_batch_5layers_calibrated.sbf")