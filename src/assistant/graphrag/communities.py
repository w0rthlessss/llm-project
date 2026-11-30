"""Сообщества графа и их сводки. Требование FR-3."""

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    # TODO: снять направление рёбер, разбить с учётом weight, вернуть Community с номерами по порядку
    
    undir = nx.Graph()
    undir.add_nodes_from(sorted(graph.nodes))
    
    for src, trg, edge in sorted(graph.edges(data=True)):
        prev = undir.get_edge_data(src, trg, default={})
        w = prev.get("weight", 0) + edge["weight"]
        undir.add_edge(src, trg, weight=w)
    
    if(not undir.number_of_edges()):
        groups = [node for node in undir]
    else:
        groups = nx.community.louvain_communities(undir, weight="weight", seed=0)
    
    groups = sorted(sorted(group) for group in groups)
    return [Community(community_id=index, nodes=nodes) for index, nodes in enumerate(groups)]
    
    raise NotImplementedError("Реализуйте detect_communities")


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    # TODO: собрать факты и подсчёты сообщества, попросить модель написать сводку
    raise NotImplementedError("Реализуйте summarize_community")
