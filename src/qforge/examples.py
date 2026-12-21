"""Short example chapters (EN / FR / AR) used by the demo app and the Colab demo notebook.
The NLP chapter is our own summary of the course's Week 12-13 topics (also in docs/demo_chapter_nlp.txt)."""

# name shown in the app's example menu -> passage text (one paragraph per line)
EXAMPLES = {
    "English · NLP (modern systems)": (
        'Modern NLP systems combine a language model with other components such as a retriever, external tools, memory and guardrails. Predictive NLP assigns a fixed label or score to an input, for example a sentiment class or a spam decision. Generative NLP produces new text, such as an answer, a summary or a piece of code. A generative language model writes text by predicting the next token, one token at a time. A decoding strategy then chooses which token to emit at each step. Greedy decoding is the simplest strategy: it always picks the token with the highest probability. Top-p sampling, also called nucleus sampling, keeps the smallest set of tokens whose cumulative probability reaches the threshold p and samples from that set. Fluent text is not always correct text, because next-token prediction does not check facts.\n'
        'A useful assistant is built in several stages. Pretraining teaches the model general language patterns from very large text collections. Instruction tuning then trains the model on pairs of instructions and desired responses. Preference alignment finally teaches the model which responses people prefer. Reinforcement learning from human feedback, known as RLHF, trains a reward model from human rankings of candidate responses. Direct preference optimization, or DPO, was introduced by Rafailov and colleagues in 2023. DPO learns directly from pairs of preferred and rejected responses without a separate reward model.\n'
        'Retrieval-augmented generation, or RAG, was proposed by Lewis and colleagues in 2020 to give a language model external evidence before it answers. A RAG system first splits its documents into smaller passages called chunks. Consecutive chunks often overlap by a few words so that an idea is not cut in half. Each chunk is converted into an embedding, a vector of numbers that represents its meaning. The embeddings and the original text are stored together in a vector database. When a user asks a question, the question is also converted into an embedding. A similarity search then returns the top-k chunks whose vectors are closest to the question. The retrieved text is added to the prompt, and the language model writes an answer based on this evidence. RAG reduces hallucinations because the answer can be checked against its sources.\n'
        'An agent is a language model that can choose actions and call external tools such as a calculator or a search engine. After each tool call, the agent reads the result and decides whether to stop or take another action. Reasoning models spend more computation at inference time to solve difficult problems. DeepSeek-R1, released in 2025, used reinforcement learning to improve its reasoning. Multimodal models connect text with images, audio and video.\n'
        'A Mixture-of-Experts model, or MoE, replaces one large feed-forward layer with several smaller expert networks. For each token, a router selects only a small number of experts, for example two out of eight. The MoE architecture therefore increases the total number of parameters without increasing the computation for each token. The main risk of generative models is hallucination: the model states false information in a confident tone.\n'),
    "English · biology": (
        "In this chapter we will see how cells produce energy. "
        "Cellular respiration is the process by which cells break down glucose to release energy. "
        "It takes place mainly in the mitochondria, which are often called the powerhouse of the cell. "
        "The process produces about 36 molecules of ATP for each molecule of glucose. "
        "Oxygen is needed because it accepts the electrons at the end of the electron transport chain. "
        "Without oxygen, cells switch to fermentation, which produces only 2 molecules of ATP. "
        "In 1937, Hans Krebs described the citric acid cycle, a key stage of respiration. "
        "Photosynthesis is the opposite process: green plants use light energy to make glucose in the chloroplasts."),
    "Français · histoire": (
        "Dans ce chapitre, nous étudions les débuts de la Révolution française. "
        "La Révolution française commence en 1789 avec la réunion des États généraux à Versailles. "
        "Le 14 juillet 1789, les Parisiens prennent la Bastille, une prison royale qui symbolise le pouvoir du roi. "
        "En août 1789, l'Assemblée nationale adopte la Déclaration des droits de l'homme et du citoyen. "
        "Le roi Louis XVI tente de fuir en juin 1791 mais il est arrêté à Varennes. "
        "La monarchie est abolie en septembre 1792 et la Première République est proclamée."),
    "العربية · جغرافيا": (
        "يعد نهر النيل أطول نهر في العالم، إذ يبلغ طوله حوالي 6650 كيلومترا. "
        "ينبع النيل من بحيرة فيكتوريا ويصب في البحر الأبيض المتوسط. "
        "يمر النيل عبر إحدى عشرة دولة، منها مصر والسودان وأوغندا. "
        "وقد اعتمد المصريون القدماء على فيضان النيل في الزراعة منذ آلاف السنين. "
        "وفي عام 1970 اكتمل بناء السد العالي في أسوان للتحكم في الفيضان وتوليد الكهرباء."),
}
