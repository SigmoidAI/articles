# Face Verification from Scratch using ResNet-18

Welcome to an article dedicated to Face Verification from Scratch using ResNet-18.
Buckle up, prepare your coffee, and get ready to dive into one of the most exciting areas of modern computer vision: teaching machines to decide whether two faces belong to the same person.

## Article Summary

The proposed article focuses on building a face verification pipeline using the Labeled Faces in the Wild (LFW) dataset and ResNet-18 as the backbone for feature extraction. By combining triplet sampling with triplet loss, we train the network to generate discriminative embeddings, enabling robust comparison of facial identities.

## Getting Started

Follow the following steps to check how Deep Belief Networks work for classification
of handwritten digits!


1. **Create a New Project**: Create a new empty Python Project and navigate to the
 project directory.

    ```sh
    cd face_verification_project
    ```

2. **Prepare Your Environment**: Before you begin, make sure you have a virtual 
environment set up for your project. If not, create and activate a virtual environment:
    for Linux/Mac
    ```bash
    source venv/bin/activate
    ```

    for Windows:

    ```bash
    venv\Scripts\activate
    ```

3. **Copy the source code**: Inside the empty directory, add the file with the provided
source (`face_verification.py`) code and the requirements (`requirements.txt`).

4. **Install Requirements**: Inside your virtual environment, install the required packages from the `requirements.txt` file:

    ```sh
    pip install -r requirements.txt
    ```

5. **Run the source code**: To run the source code provided for the DBN, use the command
provided below. It can take some time, as the MNIST dataset should be installed.

    ```sh
    python face_verification.py
    ```
