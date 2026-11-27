# DeepLearning_Project
Advanced Deep Learning Project 


Dear all,

Your module project is to design and implement an Intelligent Multimodal Assistant that integrates traditional machine learning, deep learning, generative AI, and an LLM with Retrieval-Augmented Generation (RAG) into a single application.

1. Group formation and dataset selection

Each team may have a maximum of six (6) students. Please register your team in the Excel sheet available on the module’s teams channel (​project_team_and_dataset.xlsx​) by Wednesday, 21 October 2026, at 23h59. The sheet will be locked at that time.

Each team must select an image-based dataset. Within the same TP group, a dataset may be selected by only one project team. Dataset allocation is therefore first come, first served.

As soon as your team selects a dataset, announce it in the module's Microsoft Teams channel using the following format:

Team X – Dataset Y

Please check the channel before making your selection.

2. Required project components

Your project must include the following stages:

1. Exploratory Data Analysis (EDA): understand the dataset, class distribution, image properties, data quality and potential challenges.
2. Traditional machine learning baseline:  perform feature engineering where appropriate, train a traditional classifier, and evaluate it using accuracy, precision, recall and F1-score.
3. Deep learning classifier: select and implement a suitable deep learning model, optimize its hyperparameters, justify the choices in detail, and evaluate its performance against the baseline.
4. Generative AI: implement an image-generation solution that can generate images from text prompts and/or reference images. Generated images must be passed through the trained classifier to assess their predicted classes.
5. LLM with RAG: select a base LLM and build a retrieval-augmented system that answers questions about the dataset, its class labels, the images and relevant domain knowledge. It is to be implemented using Ollama.

LangChain must be used to integrate and orchestrate the four AI components. Gradio must provide the user-facing interface.

Each group may choose its own models, libraries and implementation strategies, provided that the choices are technically justified, properly evaluated and reproducible.

3. Final deliverables and presentation
Each team must submit:

- A final report of no more than five pages, covering all project stages, model choices, experimental results, hyperparameter optimisation, integration and individual contributions.
- A PowerPoint presentation summarising the methodology, results and conclusions.
- A working Gradio demonstration of the integrated assistant.
- The final report and presentation will be on 04/01/2027.

The final presentation and live demonstration must fit within the 15-minute presentation slot. The demonstration should show meaningful interactions with the application, including classification, image generation followed by classification, and domain-specific question answering where appropriate.

4. Academic integrity
The use of AI tools to carry out your assessed project work is strongly discouraged. Teams found to have relied on AI to perform the project on their behalf will be penalized accordingly.

All team members must understand and be able to explain their own contributions, code, models, experiments and results. This restriction concerns using AI tools to do the assessed work for you; it does not prohibit the implementation of the generative AI and LLM models that are explicitly required by the project.


5. Team Collaboration
Teams are encouraged to collaborate using GitHub for version control and project management. 
Each team should create a shared repository and distribute the different components of the project among its members, assigning clear responsibilities for tasks such as traditional machine learning, deep learning, generative AI, LLM + RAG, and application integration. 
Members should work on separate branches where appropriate and regularly integrate their contributions to ensure that all components work together seamlessly.

6. Details of Project
More details on the Project can be seen in the file uploaded in the Teams channel: ​Project details.pdf​

7. Project Tech Stack Summary



Layer

Technology

Programming language

Python

Traditional ML

scikit-learn, scikit-image

Deep learning classifier

PyTorch

Image generation

PyTorch: VAE, GAN or diffusion

Local LLM and embeddings

Ollama

RAG orchestration

LangChain

Vector database

Chroma or FAISS

Application orchestration

LangChain and Python

User interface

Gradio

Collaboration and version control

GitHub



Please read the detailed project instructions carefully and plan your work accordingly. You are free to seek guidance and clarification from us during the Monday class sessions. 
