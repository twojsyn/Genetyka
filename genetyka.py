import numpy as np
import random
from numpy.ma.extras import average
from multiprocessing import Pool
import matplotlib.pyplot as plt


ROZMIAR_POKOLENIA = 30  #liczba rodziców
WIELKOSC_CHROMOSOMU = 8  #długość liczby binarnej
PRAWD_KRZYŻOWANIA = 0.7  #prawdopodobieństwo na zajście krzyżowania
PRAWD_MUTACJI  = 0.05  #prawdopodobienstwo wystapienia mutacji


def function(x):
    return np.sin(3*x) + np.exp(-x**2)


def pierwsze_pokolenie(ROZMIAR_POKOLENIA):  #Funkcja generująca 1 pokolenie
    lista_bin_r = []
    for j in range(ROZMIAR_POKOLENIA):
        osobnik  = ''
        for i in range(WIELKOSC_CHROMOSOMU):
            x = random.randint(0, 1)
            osobnik += str(x)
        lista_bin_r.append(osobnik)
    return lista_bin_r


def dec(lista_bin):  #Funkcja zmieniajaca liczby binarne na dziesietne i przeskalowująca, by
    return [int(osobnik, 2) / 50 for osobnik in lista_bin]


def lista_funkcji(lista):  #Funkcja wyliczająca wartości funkcji
    return [function(i) for i in lista]


def lista_prawdopodobienstwa(lista):
    lista_fun = lista_funkcji(lista)

    min_f = min(lista_fun)
    if min_f < 0:
        lista_fun = [f - min_f + 1e-6 for f in lista_fun]
    suma = sum(lista_fun)
    return [f / suma for f in lista_fun]


def wybor(lista_bin_r, lista_pro_r):
    indeksy_r = np.random.choice(len(lista_bin_r), 2, True, lista_pro_r)
    rodzic1 = lista_bin_r[indeksy_r[0]]
    rodzic2 = lista_bin_r[indeksy_r[1]]

    lista_wybor = [rodzic1, rodzic2]
    return lista_wybor, indeksy_r


def krzyzowanie(lista_wybor):
    d1 = []
    d2 = []

    if np.random.random() < PRAWD_KRZYŻOWANIA:
        n = np.random.randint(1, WIELKOSC_CHROMOSOMU)
        for i in range(2):
            d1.append(lista_wybor[i][:n])
            d2.append(lista_wybor[i][n:])

        wyniki = []
        wyniki.append(d1[0] + d2[1])
        wyniki.append(d1[1] + d2[0])
    else:
        wyniki = []
        for i in lista_wybor:
            wyniki.append(str(i))
    return wyniki


def mutacje(lista_wybor):
    wyniki = krzyzowanie(lista_wybor)
    for i in range(0, 2):
        mutacja = []
        for k in wyniki[i]:
            mutacja.append(k)
        for j in range(len(mutacja)):
            if np.random.random() < PRAWD_MUTACJI:
                if mutacja[j] == '0':
                    mutacja[j] = '1'
                else:
                    mutacja[j] = '0'
                wyniki[i] = "".join(mutacja)
    return wyniki


if __name__ == '__main__':
    lista_bin_p = pierwsze_pokolenie(ROZMIAR_POKOLENIA)
    lista_p = dec(lista_bin_p)

    with Pool(processes=2) as pool:
        wynik_funkcji = pool.apply_async(lista_funkcji, (lista_p,))
        wynik_prawd = pool.apply_async(lista_prawdopodobienstwa, (lista_p,))

        lista_fun_p = wynik_funkcji.get()
        lista_pro_p = wynik_prawd.get()

    pokolenia = int(input("Podaj liczbę symulowanych pokoleń: "))

    historia_najlepszych = []

    if pokolenia == 1:
        lista_bin_d = lista_bin_p.copy()
    else:
        for j in range(1, pokolenia):
            if j == 1:
                lista_bin_r = lista_bin_p.copy()
            else:
                lista_bin_r = lista_bin_d

            lista_r = dec(lista_bin_r)
            lista_pro_r = lista_prawdopodobienstwa(lista_r)
            lista_fun_r = lista_funkcji(lista_r)

            historia_najlepszych.append(max(lista_fun_r))
            najlepszy_osobnik = lista_bin_r[np.argmax(lista_fun_r)]
            lista_bin_d = []

            for i in range(int(ROZMIAR_POKOLENIA / 2)):
                lista_wybor, indeksy_r = wybor(lista_bin_r, lista_pro_r)
                wyniki = mutacje(lista_wybor)
                lista_bin_d.extend(wyniki)

            najslabsze_id = np.argmin(lista_funkcji(dec(lista_bin_d)))
            lista_bin_d[najslabsze_id] = najlepszy_osobnik

    lista_d = dec(lista_bin_d)

    with Pool(processes=2) as pool:
        wynik_funkcji = pool.apply_async(lista_funkcji, (lista_d,))
        wynik_prawd = pool.apply_async(lista_prawdopodobienstwa, (lista_d,))

        lista_fun_d = wynik_funkcji.get()
        lista_pro_d = wynik_prawd.get()

    srednia_p = average(lista_fun_p)
    srednia_d = average(lista_fun_d)
    najlepszy_osobnik = max(lista_fun_d)

    print("1 pokolenie:", lista_bin_p)
    print(pokolenia, "pokolenie:", lista_bin_d)

    if srednia_p < srednia_d:
        print("Pokolenie", pokolenia, "jest lepsze od 1 pokolenia")
    elif srednia_p == srednia_d:
        print("Pokolenie", pokolenia, "jest takie samo jak 1 pokolenie")
    else:
        print("Pokolenie", pokolenia, "jest gorsze od 1 pokolenia")
    print("Srednie wartosc funkcji dla pokolenia 1:", srednia_p)
    print("Srednie wartosc funkcji dla pokolenia", pokolenia, ":", srednia_d)
    print("Wartość funkcji dla najlepszego osobnika:", najlepszy_osobnik)

    plt.scatter(lista_d, lista_fun_d, color='green', s=30, label='Ostatnie pokolenie', zorder=5)

    plt.axhline(y=1.7927, color='red', linestyle='--', label='Max teoretyczny (1.79)')
    plt.title("Gdzie są Twoi osobnicy?")
    plt.xlabel("Wartość x")
    plt.ylabel("f(x)")
    plt.legend()
    plt.grid(True)
    plt.show()
    # Wykres 2: Postęp algorytmu (Zbieżność)
    plt.plot(range(1, len(historia_najlepszych) + 1), historia_najlepszych, color='orange', linewidth=2)
    plt.title("Postęp obliczeń (Najlepszy wynik)")
    plt.xlabel("Pokolenie")
    plt.ylabel("Wartość funkcji")
    plt.grid(True)
    plt.show()