"""Build the plain academic VisionGuard report as DOCX."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
SCREENSHOTS = REPORTS / "screenshots"
OUTPUT = REPORTS / "Muhammad_Haris_VisionGuard_Report.docx"


def set_cell_border(cell, color="B7B7B7", size="6"):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = "w:" + edge
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:color"), color)


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def add_hyperlink(paragraph, text, url):
    part = paragraph.part
    rel_id = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), rel_id)
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    props.append(underline)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "000000")
    props.append(color)
    run.append(props)
    text_element = OxmlElement("w:t")
    text_element.text = text
    run.append(text_element)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def keep_with_next(paragraph):
    paragraph.paragraph_format.keep_with_next = True


def add_heading(document, text, level=1):
    paragraph = document.add_paragraph(style=f"Heading {level}")
    paragraph.add_run(text)
    keep_with_next(paragraph)
    return paragraph


def add_body(document, text):
    paragraph = document.add_paragraph(text)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return paragraph


def add_figure(document, path, caption, width=6.25):
    if not path.exists():
        return
    picture = document.add_paragraph()
    picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture.paragraph_format.keep_with_next = True
    picture.add_run().add_picture(str(path), width=Inches(width))
    cap = document.add_paragraph(caption, style="Caption")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_table(document, headers, rows, widths):
    table = document.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for index, (header, width) in enumerate(zip(headers, widths, strict=True)):
        cell = table.rows[0].cells[index]
        cell.width = Inches(width)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(header)
        run.bold = True
        set_cell_border(cell)
    set_repeat_table_header(table.rows[0])
    for row_values in rows:
        cells = table.add_row().cells
        for index, (value, width) in enumerate(zip(row_values, widths, strict=True)):
            cells[index].width = Inches(width)
            cells[index].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            paragraph = cells[index].paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if index == 0 else WD_ALIGN_PARAGRAPH.CENTER
            paragraph.add_run(str(value))
            set_cell_border(cells[index])
    document.add_paragraph()
    return table


doc = Document()
section = doc.sections[0]
section.page_width = Inches(8.5)
section.page_height = Inches(11)
section.top_margin = Inches(0.85)
section.bottom_margin = Inches(0.85)
section.left_margin = Inches(0.9)
section.right_margin = Inches(0.9)
section.header_distance = Inches(0)
section.footer_distance = Inches(0)

styles = doc.styles
normal = styles["Normal"]
normal.font.name = "Times New Roman"
normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
normal.font.size = Pt(12)
normal.font.color.rgb = RGBColor(0, 0, 0)
normal.paragraph_format.line_spacing = 1.15
normal.paragraph_format.space_after = Pt(6)

for name, size in (("Title", 18), ("Heading 1", 14), ("Heading 2", 12)):
    style = styles[name]
    style.font.name = "Times New Roman"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    style.font.size = Pt(size)
    style.font.bold = True
    style.font.color.rgb = RGBColor(0, 0, 0)
    style.paragraph_format.space_before = Pt(10 if name != "Title" else 0)
    style.paragraph_format.space_after = Pt(6)

caption = styles["Caption"]
caption.font.name = "Times New Roman"
caption._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
caption.font.size = Pt(10)
caption.font.italic = True
caption.font.color.rgb = RGBColor(0, 0, 0)
caption.paragraph_format.space_after = Pt(8)

# Cover page
doc.add_paragraph()
doc.add_paragraph()
title = doc.add_paragraph(style="Title")
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
title.add_run("VisionGuard AI Image Detector")
subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = subtitle.add_run("MLOps Project Report")
run.bold = True
run.font.size = Pt(14)

doc.add_paragraph()
for label, value in (
    ("Name", "Muhammad Haris"),
    ("Roll Number", "[Add roll number]"),
    ("Project", "Visionguard-AI-Image-Detector"),
    ("Graded Commit", "3c35427; replace after final push"),
):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    lead = paragraph.add_run(label + ": ")
    lead.bold = True
    paragraph.add_run(value)

paragraph = doc.add_paragraph()
paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
paragraph.add_run("GitHub: ").bold = True
add_hyperlink(paragraph, "github.com/RaoHaris535/Visionguard-AI-Image-Detector", "https://github.com/RaoHaris535/Visionguard-AI-Image-Detector")
paragraph = doc.add_paragraph()
paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
paragraph.add_run("DagsHub: ").bold = True
add_hyperlink(paragraph, "dagshub.com/RaoHaris535/Visionguard-AI-Image-Detector", "https://dagshub.com/RaoHaris535/Visionguard-AI-Image-Detector")
paragraph = doc.add_paragraph()
paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
paragraph.add_run("Live API URL: ").bold = True
paragraph.add_run("Pending cloud account authorization")

doc.add_paragraph()
disclosure = doc.add_paragraph()
disclosure.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
disclosure.add_run("AI assistance disclosure. ").bold = True
disclosure.add_run("I used OpenAI Codex to help structure the repository, implement and test the code, run experiments, prepare documentation, and format this report. I reviewed the reported results and remain responsible for understanding and submitting the work.")
doc.add_page_break()

add_heading(doc, "Project Overview")
add_body(doc, "I built VisionGuard as an end-to-end MLOps project that classifies an uploaded image as AI-generated or real. I versioned the dataset with DVC, trained two TensorFlow models, tracked experiments in MLflow on DagsHub, registered the selected model, built a Flask application with a database history, and prepared Docker and cloud deployment files. The classifier returns a probability-based signal. I do not treat its output as forensic proof or use it as the sole basis for a high-impact decision.")

add_heading(doc, "Task 1 Data Understanding and Versioning")
add_heading(doc, "1.1 Environment", 2)
add_body(doc, "I used an isolated Python 3.12 environment managed with uv and locked the dependencies in uv.lock. I used TensorFlow CPU 2.21.0 because the available machine did not require a CUDA runtime for this assignment. The repository documents the command that prints the Python version, TensorFlow version, installed packages, and visible GPU devices.")

add_heading(doc, "1.2 Dataset Audit", 2)
add_body(doc, "I wrote an audit script that opened every file and recorded its class, file size, width, height, colour mode, format, and SHA-256 content hash. The dataset contained 975 readable images: 539 AI-generated images and 436 real images. I found no corrupt files. I found one exact duplicate pair and excluded it before creating the split. The final deterministic split contained 681 training images, 146 validation images, and 146 test images.")

add_heading(doc, "1.3 Visual Exploration", 2)
add_figure(doc, FIGURES / "sample_grid.png", "Figure 1. Sample images from both classes.", 6.1)
add_body(doc, "I found substantial visual overlap between the classes because both include portraits, animals, objects, and landscapes. This reduced the chance that a model could solve the problem from subject matter alone. Some generated images also appeared realistic, while some real images had compression or editing artifacts.")
add_figure(doc, FIGURES / "dimension_histograms.png", "Figure 2. Width, height, and file-size distributions by class.", 6.1)
add_body(doc, "The source images had different dimensions and file sizes. I therefore resized them with aspect-ratio-preserving padding instead of stretching them. This kept subjects in their original proportions while producing the fixed tensor shape required for batching.")

add_heading(doc, "1.4 DVC", 2)
add_body(doc, "I first used a small CSV in a separate toy repository to practise DVC. I tracked two versions, returned to the older version, pushed the data to remote storage, deleted the local copy, and recovered it with dvc pull. I then tracked the real dataset through DagsHub storage. Git stores the small data/raw.dvc pointer, which contains the object hash and metadata. The image files remain outside Git so repository history does not grow by hundreds of megabytes.")

add_heading(doc, "Task 2 Model Development")
add_heading(doc, "2.1 Input Pipeline", 2)
add_body(doc, "I created a tf.data pipeline from the tracked split files. The pipeline reads each path, decodes the image, converts it to RGB, resizes it to 224 by 224 pixels with padding, batches the examples, and prefetches the next batch. I applied random flip, rotation, zoom, and contrast changes only to the training data. Validation and test inputs remain deterministic.")
add_figure(doc, FIGURES / "augmented_batch.png", "Figure 3. One augmented training batch.", 5.9)

add_heading(doc, "2.2 Baseline CNN", 2)
add_body(doc, "I built a small CNN from convolution, batch-normalization, pooling, dropout, and dense layers with one sigmoid output. The convolution layers learn local image patterns, pooling reduces spatial size, normalization stabilizes training, and dropout reduces overfitting. I used binary cross-entropy because this is a two-class probability problem and used Adam as the optimizer.")
add_figure(doc, FIGURES / "baseline_model_summary.png", "Figure 4. Baseline model summary with output shapes and parameter counts.", 5.1)

add_heading(doc, "2.3 Transfer Learning", 2)
add_body(doc, "I loaded MobileNetV2 with ImageNet weights and removed its original classifier. I first froze the backbone and trained a new pooling, dropout, and sigmoid head. I then unfroze only the last block and continued with a smaller learning rate. I used the MobileNetV2 preprocessing function in both training and inference so the model receives the same numeric input range in both places.")

add_heading(doc, "2.4 Training Discipline", 2)
add_body(doc, "I fixed the random seeds and used early stopping, model checkpointing on validation loss, and learning-rate reduction. The combined transfer-learning history reached its best validation point at epoch 35. The checkpoint callback retained the strongest weights instead of simply keeping the final epoch.")
add_figure(doc, FIGURES / "transfer_training_curves.png", "Figure 5. Transfer-learning loss and accuracy curves with the best epoch marked.", 6.1)

add_heading(doc, "2.5 Evaluation", 2)
add_body(doc, "I selected each decision threshold on the validation set by F1 score and fixed it before the final test evaluation. I evaluated the held-out test set once. For this application, I consider a false positive more harmful because labelling a real photograph as fake may wrongly accuse its creator. I therefore considered precision and the confusion matrix alongside F1 and ROC-AUC.")
add_table(
    doc,
    ["Model", "Threshold", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
    [
        ["Custom CNN", "0.395", "0.548", "0.552", "0.975", "0.705", "0.612"],
        ["MobileNetV2", "0.550", "0.774", "0.808", "0.778", "0.792", "0.828"],
    ],
    [1.55, 0.8, 0.8, 0.8, 0.7, 0.6, 0.8],
)
add_body(doc, "I selected the MobileNetV2 model because it improved test F1 by 0.087 and ROC-AUC by 0.216. The baseline's very high recall came from predicting the AI class too often, so it did not provide a balanced decision rule.")
add_figure(doc, FIGURES / "transfer_confusion_matrix.png", "Figure 6. Confusion matrix for the selected transfer model.", 3.8)
add_figure(doc, FIGURES / "transfer_roc_curve.png", "Figure 7. ROC curve for the selected transfer model.", 4.5)

add_heading(doc, "2.6 Error Analysis", 2)
add_figure(doc, FIGURES / "misclassified_grid.png", "Figure 8. Ten misclassified test images with short hypotheses.", 6.2)
add_body(doc, "I reviewed ten mistakes individually. Common sources of ambiguity were blur, compression, illustration-like texture, smooth skin, watermarks, and visually simple scenes. These errors show that the model may respond to production artifacts as well as semantic evidence, which is another reason to present the result as a probability rather than proof.")

add_heading(doc, "2.7 Keras Tuner", 2)
add_body(doc, "I first tested the tuner workflow on Fashion-MNIST. I then ran eight VisionGuard trials over learning rate, dropout, and the number of unfrozen MobileNetV2 layers. The best short trial used 40 unfrozen layers, dropout 0.20, and a learning rate of 0.00003, with validation ROC-AUC 0.863. Unfrozen depth had the clearest effect because it controls how much of the pretrained representation adapts to this dataset. I did not automatically promote the highest tuner score because repeated selection on one validation set can overfit that set.")

add_heading(doc, "Task 3 Experiment Tracking")
add_heading(doc, "3.1 Local MLflow Lab", 2)
add_body(doc, "I trained a small Fashion-MNIST model and logged its parameters, per-epoch metrics, learning curve, and model to a local MLflow server. Two learning rates produced validation accuracies of 0.909 and 0.887 after three epochs. In my use of MLflow, an experiment groups related runs, a run represents one execution, a parameter is an input setting, a metric is a measured value, an artifact is an output file or model, and a tag is searchable descriptive metadata.")
add_figure(doc, SCREENSHOTS / "mlflow-local-comparison.png", "Figure 9. Local MLflow experiment view used for the tool lab.", 6.1)

add_heading(doc, "3.2 DagsHub Setup", 2)
add_body(doc, "I connected the GitHub repository to DagsHub and configured the MLflow tracking address and token through environment variables. I kept .env and .dvc/config.local outside Git. I also repeated the toy MLflow run against DagsHub to confirm that remote tracking worked.")

add_heading(doc, "3.3 Instrumented Training", 2)
add_body(doc, "I logged the baseline manually and used TensorFlow autologging for the transfer model. Manual logging gave me exact control over names, tags, and selected artifacts. Autologging captured framework parameters and training histories with less code, although its output was broader and less selective. Both runs include the seed, Git revision, DVC data version, hyperparameters, epoch metrics, and final evaluation.")

add_heading(doc, "3.4 Artifacts", 2)
add_body(doc, "I attached the confusion matrix, ROC curve, split manifests, package list, and trained Keras model to the relevant run. These files allow another person to connect a reported result to its data split, environment, and saved model.")

add_heading(doc, "3.5 Experiment Comparison", 2)
add_body(doc, "I ran six controlled experiments in which one main fine-tuning choice changed. I compared them on validation data and kept the test set outside this search.")
add_table(
    doc,
    ["Experiment", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
    [
        ["Fewer unfrozen layers", "0.795", "0.778", "0.875", "0.824", "0.852"],
        ["Reference", "0.781", "0.812", "0.789", "0.800", "0.802"],
        ["More unfrozen layers", "0.760", "0.762", "0.810", "0.785", "0.790"],
        ["Higher dropout", "0.753", "0.788", "0.703", "0.743", "0.727"],
        ["Lower learning rate", "0.637", "0.611", "0.918", "0.734", "0.666"],
        ["No fine-tuning", "0.637", "0.613", "0.899", "0.729", "0.677"],
    ],
    [2.2, 0.85, 0.85, 0.7, 0.6, 0.8],
)
add_body(doc, "The fewer-unfrozen-layers experiment gave the best short validation result. I kept it as an ablation rather than replacing the released model because the registered transfer run completed the full training and evaluation procedure.")

add_heading(doc, "3.6 Model Registry", 2)
add_body(doc, "I registered two versions of visionguard-classifier. Version 1 is the transfer model and has the champion alias; version 2 preserves the baseline. I wrote a separate script that loads the model by alias and classifies one image. The verification prediction returned AI-generated with probability 0.563 at threshold 0.55. The serving application downloads the artifact during release and does not contact DagsHub for every request.")

add_heading(doc, "Task 4 Flask Web Application")
add_heading(doc, "4.1 Inference Module", 2)
add_body(doc, "I load the champion model once when the process starts. Loading it for every request would add latency and repeatedly allocate a large TensorFlow model. The inference module performs the same RGB conversion, resize with padding, MobileNetV2 preprocessing, and thresholding used during evaluation.")

add_heading(doc, "4.2 Routes and Validation", 2)
add_body(doc, "I created upload, result, history, and health routes. The upload route rejects unsupported extensions, requests above the configured size, and files that cannot be decoded as images. I sanitize filenames before display or logging and process the uploaded bytes in memory without saving the original image.")
add_figure(doc, SCREENSHOTS / "error-type.png", "Figure 10. Rejection of an unsupported file type.", 5.4)
add_figure(doc, SCREENSHOTS / "error-corrupt.png", "Figure 11. Rejection of a file that cannot be decoded as an image.", 5.4)
add_figure(doc, SCREENSHOTS / "error-size.png", "Figure 12. Rejection of a file above the configured limit.", 5.4)

add_heading(doc, "4.3 Interface", 2)
add_body(doc, "I created a simple upload page, a result page that shows the label and confidence, and a history page. I also display a caveat so the user understands that the classification is uncertain.")
add_figure(doc, SCREENSHOTS / "web-home.png", "Figure 13. Upload page.", 6.0)
add_figure(doc, SCREENSHOTS / "web-result.png", "Figure 14. Prediction result page.", 6.0)

add_heading(doc, "4.4 Configuration and Production Server", 2)
add_body(doc, "I read the model path, threshold, database address, inference mode, remote API address, and keys from environment variables. I run the application with Gunicorn and debug mode disabled. This avoids exposing stack traces and avoids the development reloader in a production process.")
add_figure(doc, SCREENSHOTS / "web-health.png", "Figure 15. Application health response.", 5.8)

add_heading(doc, "Task 5 Database Trail")
add_body(doc, "I record each completed prediction in the database. The record includes the time, sanitized filename, SHA-256 content hash, label, AI probability, confidence, threshold, model version, and inference source. PostgreSQL is used in the Compose stack, while SQLite supports lightweight local work. I store the content hash for traceability but do not retain the uploaded image.")
add_figure(doc, SCREENSHOTS / "web-history.png", "Figure 16. Prediction history page.", 6.0)

add_heading(doc, "Task 6 Containerization and Continuous Integration")
add_heading(doc, "6.1 Docker Practice", 2)
add_body(doc, "I practised running a prepared image, mapping a port, mounting a volume, reading logs, opening a shell, and listing and removing containers and images. An image is an immutable package, a container is a running instance, a layer is a cached filesystem change, a volume stores persistent data, and a port mapping connects a host port to a container port.")

add_heading(doc, "6.2 Dockerfile", 2)
add_body(doc, "I used python:3.12-slim, disabled the pip cache, created a non-root visionguard user, added a health check, and kept secrets out of the image. I copy dependency metadata before source code so application edits can reuse the expensive dependency layer. I selected tensorflow-cpu because inference does not require CUDA on the target service.")

add_heading(doc, "6.3 Compose Stack", 2)
add_body(doc, "I defined web and PostgreSQL services on a private Compose network. The web service reaches the database through db:5432 and waits for the database health check. PostgreSQL uses a named volume and does not publish a host port. Passwords come from an untracked .env file, and .env.example documents every required value. I package the champion model into the image so requests do not depend on DagsHub availability.")

add_heading(doc, "6.4 Image Analysis", 2)
add_body(doc, "The original image that installed the full training environment measured 728.8 MB in compressed form. Docker history showed that the dependency installation created the largest layer, approximately 2.58 GB before compression. I changed the Dockerfile to install only serving dependencies and excluded DVC, MLflow, Keras Tuner, plotting libraries, pandas, and scikit-learn. The optimized build was interrupted when I was asked to produce the report, so I have not invented an after-size result.")

add_heading(doc, "6.5 Operations and Troubleshooting", 2)
add_body(doc, "I documented commands for starting, stopping, restarting, viewing logs, checking service health, and opening a shell. The troubleshooting exercise changes MODEL_PATH to a missing file, identifies the startup failure in the web logs, restores the correct path, and recreates the service. A normal docker compose down preserves the named database volume.")

add_heading(doc, "6.6 GitHub Actions", 2)
add_body(doc, "I configured GitHub Actions to run Ruff and pytest under Python 3.11 and 3.12 and to build the Docker image. Run 39586026445 completed successfully for both Python versions and the Docker job. The README shows the workflow badge. I keep workflow credentials in GitHub repository or environment secrets because values written in workflow YAML would become part of repository history.")

add_heading(doc, "Task 7 API Deployment")
add_body(doc, "I created a separate inference API with /health and /predict routes. The API loads the model once, validates uploads, uses the same preprocessing as training, and requires an X-API-Key value. Dockerfile.api and cloudbuild.yaml prepare the service for Google Cloud Run in asia-south1. I did not deploy a public endpoint because cloud project selection, billing acknowledgement, and secret creation require access to my own cloud account. I must add the live URL and an external-network Postman screenshot after I authorize that final deployment.")

add_heading(doc, "Task 8 Flask and API Integration")
add_body(doc, "I added a remote inference mode to the local Flask application. In this mode, the web application sends the image to the protected API, reads the JSON result, and stores it in the same history database with remote as the inference source. I verified this path against the local API service with AI and real examples. The remaining step is to point the same configuration at the public cloud URL.")
add_figure(doc, SCREENSHOTS / "remote-inference-history.png", "Figure 17. History records produced through the API-backed inference path.", 6.0)

add_heading(doc, "Conclusion")
add_body(doc, "I completed the local MLOps workflow for VisionGuard. I audited and versioned the data, trained and compared two models, tracked experiments, registered a champion model, built the web application and database trail, prepared container and CI files, and verified both local and API-backed inference. The MobileNetV2 model performed better than the custom CNN, but its test ROC-AUC of 0.828 and the error analysis show that the result must be presented with caution. Before submission, I still need to add my roll number, deploy the prepared API from my cloud account, test it from another network, and update the graded commit hash.")

for paragraph in doc.paragraphs:
    for run in paragraph.runs:
        run.font.name = "Times New Roman"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        run.font.color.rgb = RGBColor(0, 0, 0)

for table in doc.tables:
    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    run.font.name = "Times New Roman"
                    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
                    run.font.size = Pt(10)
                    run.font.color.rgb = RGBColor(0, 0, 0)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUTPUT)
print(OUTPUT)
