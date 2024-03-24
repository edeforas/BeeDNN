/*
    Copyright (c) 2019, Etienne de Foras and the respective contributors
    All rights reserved.

    Use of this source code is governed by a MIT-style license that can be found
    in the LICENSE.txt file.
*/

#include <string>
#include <vector>
#include <map>

class JsonFileWriter {
public:
    JsonFileWriter();

    void clear();
    std::string to_string();
    void save(const std::string& sFile);

    void enter_section(const std::string& sSection);
    void leave_section();

    void add(const std::string& sKey, const std::string& sVal);
    void add(const std::string& sKey, int iVal);
    void add(const std::string& sKey, float fVal);
    void add(const std::string& sKey, bool bVal);

    void add_array(const std::string& sKey, int iSize, const float* pVal);

private:
    void add_string(const std::string& sKey, const std::string& s);
    
    bool _bPendingComma;
    std::string _sSectionIndent;
    std::string _sOut;
};

class JsonValue
{
public:
    enum class Type { Null, String, Number, Bool, Array, Object };

    JsonValue();
    explicit JsonValue(const std::string& value);

    Type type() const;
    bool has(const std::string& key) const;
    const JsonValue& get(const std::string& key) const;
    const JsonValue& get(size_t index) const;
    size_t size() const;

    std::string string_value() const;
    int int_value() const;
    float float_value() const;
    bool bool_value() const;
    std::vector<float> float_array() const;

    void set_object();
    void set_array();
    void set_string(const std::string& value);
    void set_number(const std::string& value);
    void set_bool(bool value);
    void add(const std::string& key, const JsonValue& value);
    void add(const JsonValue& value);

private:
    Type _type;
    std::string _scalar;
    std::map<std::string, JsonValue> _object;
    std::vector<JsonValue> _array;
};

class JsonFileReader
{
public:
    JsonFileReader();
    bool load(const std::string& sFile);
    bool loaded() const;
    const JsonValue& root() const;

private:
    bool parse(const std::string& s);
    JsonValue _root;
    bool _loaded;
};

