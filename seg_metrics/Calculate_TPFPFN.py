import SimpleITK as sitk
import seg_metrics.seg_metrics as sg

# Load your NIfTI files
pred_path = r"C:\Users\Rakib\Desktop\CIMB_precision_recall_predicated_map\Ground_truth\10118_1000118.nii.gz"
gdth_path = r"C:\Users\Rakib\Desktop\CIMB_precision_recall_predicated_map\Predicted_map\FL\10118_1000118_0000-pred.nii.gz"

pred_img = sitk.ReadImage(pred_path)
gdth_img = sitk.ReadImage(gdth_path)

# Convert images to numpy arrays if needed
pred_array = sitk.GetArrayFromImage(pred_img)
gdth_array = sitk.GetArrayFromImage(gdth_img)

# Define labels and metrics
labels = [1]  # For binary segmentation
metrics = None  # Calculate all metrics

# Calculate TP, TN, FP, FN and other metrics
outs = sg.write_metrics(labels=labels,
                        pred_img=pred_array,
                        gdth_img=gdth_array,
                        csv_file=None,
                        metrics=metrics,
                        TPTNFPFN=True)

# Print results
for out in outs:
    print(out)