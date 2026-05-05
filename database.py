import os
import chromadb
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()

class StorageManager:
    def __init__(self):
        # Neo4j Setup
        uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        user = os.getenv("NEO4J_USER", "neo4j")
        password = os.getenv("NEO4J_PASSWORD")
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        
        # ChromaDB Setup (Persistent)
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.chroma_client.get_or_create_collection(name="wiki_collection")

    def setup_graph_constraints(self):
        with self.driver.session() as session:
            session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE")
            session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (c:Community) REQUIRE c.id IS UNIQUE")

    def add_graph_triple(self, sub, rel, obj):
        rel_type = "".join(e for e in rel.replace(" ", "_").upper() if e.isalnum() or e == '_')
        if not rel_type: rel_type = "RELATED_TO"
        
        query = f"""
        MERGE (a:Entity {{name: $sub}})
        MERGE (b:Entity {{name: $obj}})
        MERGE (a)-[r:{rel_type}]->(b)
        """
        with self.driver.session() as session:
            session.run(query, sub=sub, obj=obj)

    def add_vector_doc(self, text, doc_id):
        self.collection.add(documents=[text], ids=[doc_id])

    def query_vector(self, question, n_results=3):
        results = self.collection.query(query_texts=[question], n_results=n_results)
        return "\n".join(results['documents'][0]) if results['documents'] else ""

    def query_graph(self, entity_name, limit=30):
        query = """
        MATCH (e:Entity)
        WHERE toLower(e.name) CONTAINS toLower($name)
        MATCH (e)-[r1]-(neighbor)
        OPTIONAL MATCH (neighbor)-[r2]-(second_neighbor)
        RETURN e.name, type(r1), neighbor.name, type(r2), second_neighbor.name
        LIMIT $limit
        """
        with self.driver.session() as session:
            result = session.run(query, name=entity_name, limit=limit)
            context_segments = []
            for record in result:
                context_segments.append(f"({record['e.name']}) -[{record['type(r1)']}]-> ({record['neighbor.name']})")
                if record['second_neighbor.name']:
                    context_segments.append(f"({record['neighbor.name']}) -[{record['type(r2)']}]-> ({record['second_neighbor.name']})")
            return "\n".join(list(set(context_segments)))

    # --- COMMUNITY METHODS ---
    def assign_community(self, entity_name, community_id):
        query = """
        MATCH (e:Entity {name: $name})
        MERGE (c:Community {id: $cid})
        MERGE (e)-[:BELONGS_TO]->(c)
        """
        with self.driver.session() as session:
            session.run(query, name=entity_name, cid=community_id)

    def save_community_summary(self, community_id, summary):
        query = """
        MERGE (c:Community {id: $id})
        SET c.summary = $summary
        """
        with self.driver.session() as session:
            session.run(query, id=community_id, summary=summary)

    def get_community_triples(self, community_id):
        query = """
        MATCH (e:Entity)-[:BELONGS_TO]->(c:Community {id: $id})
        MATCH (e)-[r]->(neighbor)
        RETURN e.name, type(r), neighbor.name
        """
        with self.driver.session() as session:
            result = session.run(query, id=community_id)
            return [[record["e.name"], record["type(r)"], record["neighbor.name"]] for record in result]

    def query_communities_by_entities(self, entity_names):
        query = """
        MATCH (e:Entity)-[:BELONGS_TO]->(c:Community)
        WHERE e.name IN $names
        RETURN DISTINCT c.id as id, c.summary as summary
        """
        with self.driver.session() as session:
            result = session.run(query, names=entity_names)
            return [record["summary"] for record in result if record["summary"]]

    def get_all_entities_and_rels(self):
        """Lấy toàn bộ đồ thị để phân cụm ở phía Python."""
        with self.driver.session() as session:
            nodes = session.run("MATCH (e:Entity) RETURN e.name as name")
            rels = session.run("MATCH (a:Entity)-[r]->(b:Entity) RETURN a.name as source, b.name as target")
            return [n["name"] for n in nodes], [(r["source"], r["target"]) for r in rels]

    def merge_entities(self, target_name, source_names):
        query = """
        MATCH (target:Entity {name: $target})
        MATCH (source:Entity) WHERE source.name IN $sources AND source <> target
        WITH target, source
        OPTIONAL MATCH (source)-[r]->(x)
        FOREACH (_ IN CASE WHEN r IS NOT NULL THEN [1] ELSE [] END |
            MERGE (target)-[new_r:TYPE(r)]->(x)
            SET new_r = r
        )
        WITH target, source
        OPTIONAL MATCH (y)-[r2]->(source)
        FOREACH (_ IN CASE WHEN r2 IS NOT NULL THEN [1] ELSE [] END |
            MERGE (y)-[new_r2:TYPE(r2)]->(target)
            SET new_r2 = r2
        )
        DETACH DELETE source
        """
        with self.driver.session() as session:
            try:
                session.run(query, target=target_name, sources=source_names)
            except Exception as e:
                print(f"Error merging: {e}")

    def clear_all_data(self):
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        try:
            self.chroma_client.delete_collection("wiki_collection")
        except:
            pass
        self.collection = self.chroma_client.get_or_create_collection(name="wiki_collection")

    def close(self):
        self.driver.close()

Neo4jManager = StorageManager