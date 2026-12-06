import social_network
import utils 
from pprint import pprint

if __name__ == "__main__":
    csvs = utils.get_csvs(utils.parse_cli_args())
    sn = social_network.SocialNetwork()
    sn.create_network(csvs)
    pprint(sn.network_graph._adjancency_list)