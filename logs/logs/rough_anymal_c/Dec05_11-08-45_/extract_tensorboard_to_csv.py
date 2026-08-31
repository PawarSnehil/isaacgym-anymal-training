import tensorflow as tf
import os

# Path to the TensorBoard log file
log_file_path = "events.out.tfevents.1733377126.omen.7332.0"  # Assuming you're in the log directory

# Output TXT file path
output_txt_path = "tensorboard_data.txt"

def extract_scalars_to_txt(log_file, txt_file):
    try:
        # Check if the file exists
        if not os.path.isfile(log_file):
            raise FileNotFoundError(f"Log file {log_file} not found!")

        # Open TXT file for writing
        with open(txt_file, "w") as txtfile:
            # Iterate through the TensorBoard log events
            for event in tf.compat.v1.train.summary_iterator(log_file):
                # Collect values for each scalar event
                observation_data = []
                for value in event.summary.value:
                    if value.HasField("simple_value"):  # Only process scalar values
                        observation_data.append(f"{value.tag}: {value.simple_value}")
                
                # If observation data is available, write it to the text file
                if observation_data:
                    txtfile.write("\t".join(observation_data) + "\n")
        
        print(f"Data successfully extracted to {txt_file}")
    except Exception as e:
        print(f"Error: {e}")

# Run the function to extract scalars to text
extract_scalars_to_txt(log_file_path, output_txt_path)
