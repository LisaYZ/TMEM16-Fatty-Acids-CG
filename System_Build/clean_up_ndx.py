# delete the repeating lines in the index files
# having repeating lines may be an issue pertaining to the old version of Gromacs
import argparse

def clean_up_ndx(ndx_file, output_file):
    """
    Remove the repeating lines in the index files,
    Keeps only the first occurrence of each group name.

    Parameters:
    ----------
    ndx_file : str
        The path to the input index file to be cleaned up.
    output_file : str
        The path to the output index file to be written.
    """
    seen_groups = set()
    output_lines = []

    with open(ndx_file, "r") as f:
        lines = f.readlines()
    
    group_name = None
    group_buffer = []

    for line in lines:
        if line.startswith("[") and line.strip().endswith("]"):
            # Save previous group if valid
            if group_name and group_name not in seen_groups:
                output_lines.extend(group_buffer)
                seen_groups.add(group_name)
            
            # Start new group
            group_name = line.strip()[1:-1]
            group_buffer = [line]
        else:
            # Add to current group
            group_buffer.append(line)
    # Save last group if valid
    if group_name and group_name not in seen_groups:
        output_lines.extend(group_buffer)

    # Write the cleaned up index file
    with open(output_file, "w") as f:
        f.writelines(output_lines)

# write a argparse to take the input and output files
parser = argparse.ArgumentParser(description="Clean up the index file")
parser.add_argument("input_file",  type=str, help="The path to the input index file")
parser.add_argument("output_file", type=str, help="The path to the output index file")
args = parser.parse_args()


clean_up_ndx(args.input_file, args.output_file)