def exists(x):
    return x is not None


def cycle(dl):
    while True:
        for data in dl:
            yield data
