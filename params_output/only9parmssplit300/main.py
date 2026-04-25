from pathlib import Path


CHUNK_SIZE = 300


def split_txt_files(source_dir: Path, output_dir: Path, chunk_size: int = CHUNK_SIZE) -> None:
	txt_files = sorted(source_dir.glob("*.txt"))

	if not txt_files:
		print(f"No .txt files found in: {source_dir}")
		return

	for txt_file in txt_files:
		with txt_file.open("r", encoding="utf-8") as f:
			lines = f.readlines()

		if not lines:
			print(f"Skipped empty file: {txt_file.name}")
			continue

		total_parts = (len(lines) + chunk_size - 1) // chunk_size

		for part_index in range(total_parts):
			start = part_index * chunk_size
			end = start + chunk_size
			chunk_lines = lines[start:end]

			output_name = f"{txt_file.stem}_part{part_index + 1}.txt"
			output_path = output_dir / output_name

			with output_path.open("w", encoding="utf-8") as out:
				out.writelines(chunk_lines)

		print(f"{txt_file.name} -> {total_parts} part file(s)")


def main() -> None:
	current_dir = Path(__file__).resolve().parent
	parms_output_dir = current_dir.parent

	split_txt_files(parms_output_dir, current_dir, CHUNK_SIZE)


if __name__ == "__main__":
	main()
