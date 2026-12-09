

# Charger les paramètres
def load_thetas():
    try:
        with open("thetas.txt", "r") as file:
            theta0 = float(file.readline())
            theta1 = float(file.readline())

        return theta0, theta1

    except FileNotFoundError:
        print("Erreur : lance train.py avant predict.py")
        return None, None


# Calculer le prix estimé
def estimate_price(mileage, theta0, theta1):

    # Formule demandée dans le sujet
    return theta0 + theta1 * mileage


# Programme principal
if __name__ == "__main__":

    # Charger les paramètres
    theta0, theta1 = load_thetas()

    if theta0 is not None:

        try:
            # Demander le kilométrage
            mileage = float(input("Entrez le kilométrage de la voiture : "))

            if mileage < 0:
                print("Le kilométrage doit être positif.")
            else:
                # Calculer le prix
                price = estimate_price(mileage, theta0, theta1)

                print("Prix estimé :", round(price, 2), "€")

        except ValueError:
            print("Veuillez entrer un nombre valide.")
