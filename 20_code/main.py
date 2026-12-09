"""Demo script."""
import utils 

from pprint import pprint

import social_network
import graph_algorithms


choice_prompt = """
Elija el programa a ejecutar:
0. Salir del menu
1. Grados de separacion entre dos usuarios
2. Vecinos de un usuario a k grados de separación
3. Cadena de amistad más sólida entre dos usuarios
4. Red troncal
5. Sugerencias de amistades para un usuario
6. Búsqueda de usuarios por prefijo 
7. Ranking de influencia 
8. Añadir amistad
9. Quitar amistad 
"""

def ask_int(prompt):
    while True:
        text = input(prompt)
        try:
            return int(text)
        except ValueError:
            print("Por favor, ingrese un número entero.")

def menu():
    choice = None
    while choice != 0:
        choice = ask_int(choice_prompt)
        match choice:
            case 0:
                pass
            case 1:
                #print(sn.degrees_of_separation(1, 11))
                pass
            case 2:
                #pprint(sn.kth_degree_neighbors(1, 5))
                pass
            case 3:
                #pprint(sn.strongest_chain(1,2))
                pass
            case 4:
                pprint(sn.backbone_network())
                pass
            case 5:
                # pprint(suggest_friends)
                pass
            case 6:
                pass
            case 7: 
                pass
            case 8:
                pass
            case 9:
                pass
            case _:
                print("Por favor ingrese una opción válida.")

if __name__ == "__main__":
    cli_args = utils.parse_cli_args()
    csvs = utils.get_csvs(cli_args)
    sn = social_network.SocialNetwork()
    sn.create_network(csvs)
    
    menu()