from quickmt.quickmt import Translator

t = Translator("./quickmt-en-tr/", device="auto")


def translate(input_text: str) -> str:
    input_text = input_text.strip()
    res = t(input_text, beam_size=5)
    return "".join(res)



