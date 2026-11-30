"""Сообщества графа и их сводки. Требование FR-3."""

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community
from collections import Counter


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
    
    subgraph = graph.subgraph(community.nodes)
    entities = [f"{node['name']} ({node['type']})" for _, node in sorted(subgraph.nodes(data=True))]
    
    facts = []
    rel_w = Counter()
    fail_w = Counter()
    
    for src, trg, edge in sorted(subgraph.edges(data=True)):
        src_name = subgraph.nodes[src]["name"]
        trg_name = subgraph.nodes[trg]["name"]
        rel = edge["type"]
        w = edge["weight"]
        
        facts.append(f"{src_name} -{rel}-> {trg_name} (вес {w})")
        rel_w[rel] += w
        if(rel == "FAILED"):
            fail_w[trg] += w
        
    rel_counts = "\n".join(f"{name}: {cnt}" for name, cnt in rel_w.most_common())
    fail_counts = "\n".join(f"{name}: {cnt}" for name, cnt in fail_w.most_common())
    
    response = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Составь на русском сводку сообщества до 150 слов. "
                    "Опиши основные сущности, связи и наиболее частые отказы, если они есть. "
                    "Используй только переданные факты и готовые подсчёты. "
                    "Вес означает число подтверждений по чанкам."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Сущности:\n{', '.join(entities)}\n\n"
                    f"Факты:\n{chr(10).join(facts)}\n\n"
                    f"Суммы весов по типам связей:\n{rel_counts or 'нет связей'}\n\n"
                    f"Суммы весов FAILED по узлам:\n{fail_counts or 'нет сведений об отказах'}"
                ),
            },
        ],
    )
    
    return " ".join(response.content.split()[:150])
    raise NotImplementedError("Реализуйте summarize_community")
