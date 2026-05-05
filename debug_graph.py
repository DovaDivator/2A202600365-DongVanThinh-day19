from database import StorageManager
db = StorageManager()
session = db.driver.session()

print("--- CHECK ENTITIES ---")
query = "MATCH (e:Entity) WHERE toLower(e.name) CONTAINS toLower($name) RETURN e.name LIMIT 5"
for n in ['microsoft', 'nvidia', 'jensen', 'openai']:
    res = session.run(query, name=n)
    print(f"Find {n}:", [r['e.name'] for r in res])

print("\n--- CHECK NVIDIA RELEATIONS ---")
res = session.run('MATCH (e:Entity)-[r]->(n) WHERE toLower(e.name) CONTAINS "nvidia" RETURN e.name, type(r), n.name LIMIT 10')
print("Nvidia Rels:", [f"{r['e.name']} -{r['type(r)']}-> {r['n.name']}" for r in res])

db.close()
