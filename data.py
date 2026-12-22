import torch

permitidos = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "áéíóúüñÁÉÍÓÚÜÑ0123456789"
    " \n.,;:¡!¿?«»\"'()-"
)

nombres = ["fierro_ida", "fierro_vuelta", "facundo", "ranqueles_1",
           "ranqueles_2", "quiroga", "juan_moreira"]

def cargar_libro(nombre):
    with open(f"data/raw/{nombre}.txt", encoding="utf-8") as f:
        texto = f.read()
    inicio = texto.find("*** START")
    desde = texto.find("\n", inicio) + 1
    hasta = texto.find("*** END")
    libro = texto[desde:hasta].strip()
    return libro

def limpiar(libro):
    libro = libro.split("End of Project Gutenberg")[0]
    libro = "".join(c for c in libro if c in permitidos)
    return libro

libros = []
for nombre in nombres:
    libro = cargar_libro(nombre)
    libro = limpiar(libro)
    libros.append(libro)
    print(nombre, len(libro))

print("total:", sum(len(libro) for libro in libros))

chars = sorted(set("".join(libros)))
vocab_size = len(chars)
print("vocab:", vocab_size)

stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}

def encode(s):
    return [stoi[c] for c in s]

def decode(ids):
    return "".join(itos[i] for i in ids)

frase = "¿Qué hacés, ñandú?"
print(encode(frase))
print(decode(encode(frase)))

texto = "".join(libros)
print(decode(encode(texto)) == texto)

train_texto = ""
val_texto = ""
for libro in libros:
    corte = int(0.9 * len(libro))
    train_texto += libro[:corte]
    val_texto += libro[corte:]

train = torch.tensor(encode(train_texto), dtype=torch.long)
val = torch.tensor(encode(val_texto), dtype=torch.long)

print("train:", train.shape, train.dtype)
print("val:", val.shape, val.dtype)
print(decode(val[:100].tolist()))