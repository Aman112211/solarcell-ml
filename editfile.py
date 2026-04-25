def fix_sbf(input_file, output_file, chunk_size=10):
    with open(input_file, 'r') as f:
        lines = f.readlines()

    fixed_lines = []
    current_param_index = -1
    inside_values = False

    for line in lines:
        stripped = line.strip()

        # Detect parameter
        if stripped.startswith("parameter"):
            current_param_index += 1

        # Fix simultaneous
        if "simultaneous" in stripped:
            if current_param_index == 0:
                line = "    simultaneous : 0\n"
            else:
                line = "    simultaneous : 1\n"

        # Detect values line
        if stripped.startswith("values"):
            inside_values = True
            fixed_lines.append("    values :\n")
            continue

        # Process values
        if inside_values:
            if stripped == "":
                inside_values = False
                fixed_lines.append("\n")
                continue

            # Split numbers
            nums = stripped.replace(",", " ").split()

            # Chunk into smaller lines
            for i in range(0, len(nums), chunk_size):
                chunk = nums[i:i+chunk_size]
                fixed_lines.append("    " + " ".join(chunk) + "\n")

            continue

        fixed_lines.append(line)

    with open(output_file, 'w') as f:
        f.writelines(fixed_lines)

    print(f"✅ Fixed file saved: {output_file}")


# ===== USAGE =====
fix_sbf("lhs_batch_5layers_calibrated_final.sbf", "fixed.sbf")