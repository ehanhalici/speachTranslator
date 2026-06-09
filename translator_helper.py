import pathlib

from llama_cpp import Llama

_messages_template = [
    {
        "role": "user",
        "content": [
            {
                "type": "text",
                "source_lang_code": "en",
                "target_lang_code": "tr",
                "text": "",
                "image": None
            }
        ]
    }
]

model_path = str(pathlib.Path("~/llm-models/translategemma-4b-it.Q6_K.gguf").expanduser())
model_instance = Llama(
    model_path=model_path,
    n_gpu_layers=-1,
    n_ctx=4096,
    verbose=False
)

        

def translate(text: str) -> str:
    """Metni çevirir ve geçen süreyi döndürür."""

    _messages_template[0]['content'][0]['text'] = text

    response = model_instance.create_chat_completion(
        messages=_messages_template,
        max_tokens=len(text) * 4,
        temperature=0.0
    )

    translation = response['choices'][0]['message']['content'].strip()
    return translation
