
# Charger les paramètres appris
def load_thetas():

    try:
        with open("thetas.txt", "r") as file:
            theta0 = float(file.readline())
            theta1 = float(file.readline())

        return theta0, theta1

    except FileNotFoundError:
        print("Erreur : lance train.py avant predict.py")
        return None, None


# Estimer le prix d'une voiture
def estimate_price(km, theta0, theta1):

    # Utiliser la même normalisation que pendant l'entraînement
    normalized_km = km / 100000

    # Calculer le prix estimé
    return theta0 + theta1 * normalized_km


# Programme principal
if __name__ == "__main__":

    theta0, theta1 = load_thetas()

    if theta0 is not None:

        try:
            km = float(input("Entrez le kilométrage de la voiture : "))

            if km < 0:
                print("Le kilométrage doit être positif.")

            else:
                price = estimate_price(km, theta0, theta1)

                print("Prix estimé :", round(price, 2), "€")

        except ValueError:
            print("Veuillez entrer un nombre valide.")
