from openreward.environments import Server

from featurebench import FeatureBench

if __name__ == "__main__":
    Server(environments=[FeatureBench]).run()
